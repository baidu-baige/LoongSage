"""Rollout manager for managing rollout workers.
 
This module provides classes for managing inference engines,
including replicas and health monitoring.
"""
 
import contextlib
import dataclasses
import logging
 
import ray
from sglang.srt.constants import GPU_MEMORY_TYPE_CUDA_GRAPH, GPU_MEMORY_TYPE_KV_CACHE, GPU_MEMORY_TYPE_WEIGHTS 
from coda.utils.health_monitor import RolloutHealthMonitor
from coda.utils import replica_utils
from coda.transfer_mesh import ChannelMeta
from coda.backends.sglang.speculative import (
    SpeculativeMetricsParser,
    apply_speculative_overlay,
    speculative_metrics_enabled,
    speculative_weight_update_selector,
)
from coda.backends.sglang.engine import SglangEngine
from coda.backends.replica_group import ReplicaGroup
 
logger = logging.getLogger(__name__)

# ``rollout.sglang_replicas`` group names that make up PD disaggregation.
PD_WORKER_TYPES = ("prefill", "decode")


class RolloutManager:
    """The class to run rollout manager, A model served behind a shared router, with one or more inference replicas.

    A RolloutManager may contain multiple ReplicaGroups with different
    ``num_gpus_per_replica`` (e.g. prefill TP=2, decode TP=4).
    """

    def __init__(self, config, scheduler):
        """Initialize the rollout manager.

        Args:
            config: Configuration arguments.
            scheduler: Ray scheduler for resource allocation.
        """
        self.config = config
        self._spec_metrics_parser = SpeculativeMetricsParser()
        self._validate_config()
        self.replica_groups = self._create_replica_groups(scheduler)

        self._health_monitors = []
        if self.config.rollout.use_fault_tolerance:
            for replica_group in self.replica_groups:
                monitor = RolloutHealthMonitor(replica_group)
                monitor.start()
                self._health_monitors.append(monitor)

    @property
    def is_pd_disaggregated(self) -> bool:
        """True when prefill and decode run as separate replica groups."""
        return any(g.worker_type in PD_WORKER_TYPES for g in self.replica_groups)

    def _validate_config(self):
        """Validates the configuration for the rollout manager."""

        if self.config.rollout.backend == "sglang":
            self.config = SglangEngine.validate_config(self.config)
            apply_speculative_overlay(self.config)


    def _create_replica_groups(self, scheduler):
        """
        Creates groups of inference replicas.
        Engine replicas may have different ``num_gpus_per_replica``
        (e.g. for PD disaggregation where prefill and decode use different TP sizes).
        """
        rank_offset = 0
        replica_groups: list[ReplicaGroup] = []
        new_engines_per_group: list = []
        all_init_handles: list = []

        num_gpus_per_node = self.config.rollout.num_gpus_per_node
        for worker_type, replica_cfg in self.config.rollout.sglang_replicas.items():
            num_engines = replica_utils.num_engines(replica_cfg, num_gpus_per_node)
            if num_engines == 0:
                continue

            replica_group = ReplicaGroup(
                config=self.config,
                replica_config=replica_cfg,
                scheduler=scheduler,
                num_engines=num_engines,
                worker_type=worker_type,
                rank_offset=rank_offset,
            )
            new_engines, handles = replica_group.start_engines()
            new_engines_per_group.append(new_engines)
            all_init_handles.extend(handles)
            replica_groups.append(replica_group)

            rank_offset += num_engines

        init_results = ray.get(all_init_handles) if all_init_handles else []
        _publish_engines(replica_groups, new_engines_per_group, init_results)
 
        return replica_groups

    def _health_monitoring_pause(self) -> None:
        """Pause health monitoring for all rollout engines."""
        for monitor in self._health_monitors:
            monitor.pause()
 
    def health_monitoring_resume(self) -> None:
        """Resume health monitoring for all rollout engines."""
        for monitor in self._health_monitors:
            monitor.resume()
 
    @property
    def num_new_engines(self):
        """Get the total number of newly created engines across all replicas.

        ``Trainer._init_channel_meta`` checks num_new_engines to determine whether the
        gloo master address must be refreshed for newly connected inference engines,
        and clears the counter in the same pass, before the weight update runs.

        Returns:
            int: Total count of newly created engines.
        """
        return sum(r.num_new_engines for r in self.replica_groups)

    def clear_num_new_engines(self):
        """Clear the counter of newly created engines."""
        for r in self.replica_groups:
            r.num_new_engines = 0
 
    def _staged_memory_op(self, op: str, tags, order: tuple[str, ...]):
        """Run offload/onload one worker_type at a time, blocking between stages.

        The KV transfer is a prefill-side RDMA write into memory regions decode
        registered, and ``release_memory_occupation`` deregisters those regions, so the
        receiver must be released after the sender and re-registered before it. The
        single fan-out cannot express that: ``ReplicaGroup.offload`` only fires
        ObjectRefs and the one ``ray.get`` at the end imposes no ordering.
        """
        results = []
        for worker_type in order:
            handles = [
                h
                for g in self.replica_groups
                if g.worker_type == worker_type
                for h in getattr(g, op)(tags)
            ]
            if handles:
                results.extend(ray.get(handles))
        return results

    def offload(self, tags: list[str] | None = None):
        """Offload all rollout engines to free memory.

        Args:
            tags: Memory tags to release (e.g. kv_cache, cuda_graph). None releases all.
        """
        self._health_monitoring_pause()
        if self.is_pd_disaggregated:
            # prefill first: it is the one still writing.
            return self._staged_memory_op("offload", tags, PD_WORKER_TYPES)
        handles = []
        for g in self.replica_groups:
            handles.extend(g.offload(tags))
        return ray.get(handles) if handles else []

    def onload(self, tags: list[str] | None = None):
        """Onload all rollout engines with specified tags.

        Args:
            tags: Memory tags to onload (e.g., weights, kv_cache).
        """
        handles = []
        for g in self.replica_groups:
            handles.extend(g.onload(tags))
        result = ray.get(handles) if handles else []
        return result

    def offload_kv(self):
        """Release only the KV cache (and the cuda graphs sharing that budget)."""
        self.offload(tags=[GPU_MEMORY_TYPE_KV_CACHE, GPU_MEMORY_TYPE_CUDA_GRAPH])

    def onload_weights(self):
        """Onload only the weights for all rollout engines."""
        self.onload(tags=[GPU_MEMORY_TYPE_WEIGHTS])

    def onload_kv(self):
        """Onload only the KV cache for all rollout engines."""
        self.onload(tags=[GPU_MEMORY_TYPE_KV_CACHE, GPU_MEMORY_TYPE_CUDA_GRAPH])

    def recover_faulty_engines(self):
        """Restart any dead rollout engines and update num_new_engines for update_weights detection.

        Holds every replica group's lock, so a kill the health monitor has in progress finishes
        before the dead slots are read, and no kill starts until the new engines are published.
        New engines are published only after their init() returned, so the monitor never probes
        an engine that is still starting.
        """
        with contextlib.ExitStack() as stack:
            for r in self.replica_groups:
                stack.enter_context(r.lock)

            # Start all replicas concurrently.
            new_engines_per_replica = []
            all_handles = []
            try:
                for r in self.replica_groups:
                    new_engines, handles = r.start_engines(True)
                    new_engines_per_replica.append(new_engines)
                    all_handles.extend(handles)
                init_results = ray.get(all_handles) if all_handles else []
                self._restore_colocated_memory(new_engines_per_replica)
            except BaseException:
                # Unpublished actors are invisible to the health monitor, so nobody else would kill
                # them; they would keep the pinned GPUs and the next recovery would fail on them too.
                for new_engines in new_engines_per_replica:
                    for _, engine in new_engines:
                        try:
                            ray.kill(engine)
                        except Exception:
                            logger.exception("Failed to kill a rollout engine whose recovery failed")
                raise

            _publish_engines(self.replica_groups, new_engines_per_replica, init_results)

    def _restore_colocated_memory(self, new_engines_per_replica):
        """Post-recovery: offload then onload weights for newly created engines in colocate mode."""
        release_handles = []
        new_engines_all = []
        for r, new_engines in zip(self.replica_groups, new_engines_per_replica, strict=True):
            logger.info(f"Recovered {len(new_engines)} dead rollout engines (worker_type={r.worker_type})")
            if r.config.colocate and new_engines:
                engines = [engine for _, engine in new_engines]
                release_handles.extend(engine.release_memory_occupation.remote() for engine in engines)
                new_engines_all.extend(engines)

        if release_handles:
            ray.get(release_handles)
            ray.get(
                [engine.resume_memory_occupation.remote(tags=[GPU_MEMORY_TYPE_WEIGHTS]) for engine in new_engines_all]
            )
 
    def _weight_update_selector(self) -> str:
        """Return the single SGLang weight-update selector for this run."""
        config = getattr(self, "config", None)
        return speculative_weight_update_selector(config)

    def async_update_weights(self, meta: ChannelMeta, weight_version: int):
        """Async update weights for all rollout engines.

        Each engine gets an explicit ``rank_base``, so engines of different
        parallelism tile the rollout ranks without gaps or overlap.

        Args:
            meta: The ChannelMeta.
            weight_version: Rollout model version label to expose in SGLang responses.
        """
        selector = self._weight_update_selector()
        base_meta = dataclasses.asdict(meta)
        base_meta["weight_version"] = str(weight_version)
        handles = []
        rank_base = 0
        for replica in self.replica_groups:
            # The stride must equal the engine's own world size (tp_size * pp_size).
            engine_world_size = replica.replica_config.num_gpus_per_replica
            for engine in replica.engines:
                meta_dict = {**base_meta, "engine_id": len(handles), "rank_base": rank_base}
                handles.append(engine.update_weights_from_channel.remote(meta_dict, selector))
                rank_base += engine_world_size

        rollout_world_size = meta.world_size - meta.train_world_size
        assert rank_base == rollout_world_size, (
            f"rank_base coverage is {rank_base}, expected rollout_world_size="
            f"{rollout_world_size}"
        )
        return handles

    def get_speculative_metrics(
        self,
        weight_version: int | None = None,
        timeout: float = 5.0,
    ) -> dict[str, float]:
        """Collect raw SGLang metrics and parse them for the built-in speculative feature.

        Prefill replicas are skipped in PD mode. Collection failures are warnings,
        never training failures.
        """
        config = getattr(self, "config", None)
        if not self.replica_groups or not speculative_metrics_enabled(config):
            return {}

        refs = []
        keys = []
        entries = []
        engine_state = getattr(self, "_spec_engine_state", None)
        if engine_state is None:
            engine_state = {}
            self._spec_engine_state = engine_state
        for group_index, replica in enumerate(self.replica_groups):
            if replica.worker_type == "prefill":
                continue
            for slot_index, engine in enumerate(replica.engines):
                if engine is None:
                    continue
                slot = (replica.worker_type, group_index, slot_index)
                previous = engine_state.get(slot)
                if previous is None or previous[0] is not engine:
                    generation = 0 if previous is None else previous[1] + 1
                    engine_state[slot] = (engine, generation)
                else:
                    generation = previous[1]
                refs.append(engine.get_speculative_metrics.remote())
                keys.append(
                    f"{replica.worker_type}:{group_index}:{slot_index}:g{generation}"
                )
                entries.append(replica.worker_type)

        if not refs:
            return {}

        try:
            ready, _ = ray.wait(refs, num_returns=len(refs), timeout=timeout)
        except Exception as exc:
            logger.warning("Failed waiting for speculative metrics: %s", exc)
            return {}
        ready_set = set(ready)

        raw: dict[str, dict] = {}
        for key, worker_type, ref in zip(keys, entries, refs, strict=True):
            if ref not in ready_set:
                logger.warning("Speculative metrics timed out for %s", key)
                continue
            try:
                result = ray.get(ref)
            except Exception as exc:
                logger.warning(
                    "Failed to collect speculative metrics from %s: %s", key, exc
                )
                continue
            raw[key] = {
                "worker_type": worker_type,
                "metrics": result or {},
                "weight_version": weight_version,
            }

        try:
            return self._spec_metrics_parser.parse(raw)
        except Exception:
            logger.exception("Failed to parse speculative metrics")
            return {}


def _publish_engines(replica_groups, new_engines_per_group, init_results) -> None:
    """Publish each group's new engines with their init() results (the registered worker URLs).

    ``init_results`` is the flattened ``ray.get`` of every group's init handles, in group order;
    each group has one handle per new engine.
    """
    offset = 0
    for group, new_engines in zip(replica_groups, new_engines_per_group, strict=True):
        group.publish_engines(new_engines, init_results[offset:offset + len(new_engines)])
        offset += len(new_engines)
