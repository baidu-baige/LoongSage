""" Rollout sampler with multi-data-source support. """
import asyncio
import logging
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Optional

from omegaconf import DictConfig

from coda.agentflow.trajectory_store import Trajectory, TrajectoryGroup, TrajectoryStatus
from coda.data_factory.data_source import RolloutDataSource, RolloutDataSourceWithBuffer
from coda.agentflow.agent_flow import AgentFlow
from coda.data_factory.data_filter import DataFilter
from coda.controller import (
    SLIDING_WINDOW_STRATEGY_REGISTRY,
    get_sliding_window_strategy,
    list_sliding_window_strategies,
    register_sliding_window_strategy,
)
from coda.utils import eval_utils
from coda.utils.tracking import track

logger = logging.getLogger(__name__)

# Key prefixes forwarded from RolloutSampler.metrics to the tracking backend.
_TRACKED_PREFIXES = ("rollout/", "rollout_per_ds/")


def _ds_bucket() -> dict:
    """Raw per-step metric accumulators for a single data source."""
    return {
        "rewards": [],
        "prompt_length": [],
        "response_len": [],
        "llm_response_len": [],
        "num_turns": [],
        "compactions_per_trajectory": [],
        "response_clipped": 0,
        "turn_clipped": 0,
        # Group-level correctness counters.
        "group_total": 0,
        "group_all_correct": 0,
        "group_all_wrong": 0,
        # Speculative decoding counters, summed so spec_* are ratios of sums, weighting
        # requests by verify steps.
        "spec_verify_count": 0,
        "spec_accepted_tokens": 0,
        "spec_correct_drafts": 0,
        "spec_proposed_drafts": 0,
        # Custom "metric/<spec>" trajectory metadata: spec -> per-trajectory values.
        "extra": {},
    }


def _accumulate_ds_metrics(bucket: dict, traj_group: TrajectoryGroup, data_sources: list) -> None:
    """Fold one prompt group's raw values and clip counters into ``bucket``.

    Group-level correctness is counted before data_filter.apply() so it reflects the raw
    difficulty distribution the rollout produced.
    """
    correctness = [t.is_correct for t in traj_group.trajectories]
    if correctness:
        bucket["group_total"] += 1
        if all(correctness):
            bucket["group_all_correct"] += 1
        elif not any(correctness):
            bucket["group_all_wrong"] += 1

    for t in traj_group.trajectories:
        ds_cfg = data_sources[t.ds_index]
        response_len = len(t.rollout_log_probs)
        prompt_len = len(t.tokens) - response_len
        # response_len counts the whole response space (LLM output + tool outputs +
        # re-appearing context). llm_response_len counts only tokens the LLM actually
        # generated: non-LLM positions carry rollout_weight_version == -1 (and this marker
        # is independent of loss-mask off-policy filtering, so it is a faithful "pure model
        # output" length).
        llm_response_len = sum(1 for v in t.rollout_weight_versions if v >= 0)

        bucket["rewards"].append(t.reward)
        bucket["prompt_length"].append(prompt_len)
        bucket["response_len"].append(response_len)
        bucket["llm_response_len"].append(llm_response_len)
        bucket["num_turns"].append(t.num_turns)
        max_response = ds_cfg.max_response_len_per_trajectory
        if max_response > 0 and response_len >= max_response:
            bucket["response_clipped"] += 1

        max_turns = int(ds_cfg.get("agent", {}).get("max_turns") or 0)
        if max_turns > 0 and t.num_turns >= max_turns:
            bucket["turn_clipped"] += 1

        # A compaction round produces two "compact" segments: one for the summarization
        # request and one for the agent's follow-up request built from the summary.
        num_compact_segments = sum(1 for seg in t.segments if seg.origin == "compact")
        compaction_events = (num_compact_segments + 1) // 2
        bucket["compactions_per_trajectory"].append(compaction_events)

        bucket["spec_verify_count"] += t.spec_verify_count
        bucket["spec_accepted_tokens"] += t.spec_accepted_tokens
        bucket["spec_correct_drafts"] += t.spec_correct_drafts
        bucket["spec_proposed_drafts"] += t.spec_proposed_drafts

        for spec, value in eval_utils.metadata_metrics(t.metadata).items():
            bucket["extra"].setdefault(spec, []).append(value)


def _summary_metrics(bucket: dict, key_prefix: str) -> dict[str, int | float]:
    """Summarize one bucket into ``{key_prefix}<metric>`` reward / turn / response stats.

    Every statistic is scoped to the given bucket, so the caller controls the scope by
    passing either the whole-batch accumulator or one data source's bucket.
    Keys follow the ``<domain>/<object>_<statistic>`` naming convention
    (``_mean`` / ``_max`` / ``_min`` suffixes).

    ``prompt_length`` and ``completed_count`` are deliberately absent; they are reported
    globally only, by the caller.
    """
    n = len(bucket["rewards"])
    summary: dict[str, int | float] = {}
    if n > 0:
        for name, field in (("reward", "rewards"),
                            ("response_length", "response_len"),
                            ("llm_response_length", "llm_response_len"),
                            ("num_turns", "num_turns"),
                            ("compactions", "compactions_per_trajectory")):
            values = bucket[field]
            summary[f"{key_prefix}{name}_mean"] = sum(values) / n
            summary[f"{key_prefix}{name}_max"] = max(values)
            summary[f"{key_prefix}{name}_min"] = min(values)
        summary[f"{key_prefix}response_length_clip_ratio"] = bucket["response_clipped"] / n
        summary[f"{key_prefix}turns_clip_ratio"] = bucket["turn_clipped"] / n
        summary[f"{key_prefix}compacted_trajectory_ratio"] = (
            sum(1 for v in bucket["compactions_per_trajectory"] if v > 0) / n
        )
        summary[f"{key_prefix}compaction_count"] = sum(bucket["compactions_per_trajectory"])
        for name, value in eval_utils.reduce_metadata_metrics(bucket["extra"]).items():
            summary[f"{key_prefix}{name}"] = value

    group_total = bucket["group_total"]
    if group_total > 0:
        summary[f"{key_prefix}all_correct_ratio"] = bucket["group_all_correct"] / group_total
        summary[f"{key_prefix}all_wrong_ratio"] = bucket["group_all_wrong"] / group_total

    verify_count = bucket["spec_verify_count"]
    if verify_count > 0:
        summary[f"{key_prefix}spec_verify_count"] = verify_count
        summary[f"{key_prefix}spec_accept_length"] = bucket["spec_accepted_tokens"] / verify_count
        if bucket["spec_proposed_drafts"] > 0:
            summary[f"{key_prefix}spec_accept_rate"] = (
                bucket["spec_correct_drafts"] / bucket["spec_proposed_drafts"]
            )
    return summary


class RolloutSampler:
    """
    Rollout sampling strategy with multi-data-source support.

    Each data source has its own num_prompts_per_step and datasource instance.
    The sampler launches generation tasks from all data sources concurrently.
    """
    def __init__(
        self,
        config: DictConfig,
        datasources: list[RolloutDataSourceWithBuffer],
        agentflow: AgentFlow
    ):
        self.config = config
        self.datasources = datasources
        self.agentflow = agentflow
        self.traj_queue = agentflow.traj_queue
        self.data_filter = DataFilter(config.rollout.filter)
        self.timeout = config.rollout.sampler.timeout
        self.metrics = {}
        self.is_fully_async = config.fully_async.enable
        # Staleness schedulers keyed by ds_index, fully-async only.
        self._staleness: Optional[StalenessGuard] = None
        self._staleness_guards: dict[int, StalenessGuard] = {}
        self._policies: dict[int, WindowPolicy] = {}

        if self.is_fully_async:
            # The trainer pulls one whole step per call, taking each data source's
            # quota from its own StalenessGuard; mini-batches are split inside the
            # train worker.
            self._groups_per_step_by_ds: dict[int, int] = {
                ds_index: int(ds_cfg.num_prompts_per_step)
                for ds_index, ds_cfg in enumerate(config.data_sources)
            }
            self._groups_per_step = sum(self._groups_per_step_by_ds.values())
            self._stopped = False
            self._run_gate = threading.Event()
            self._run_gate.set()  # initially not paused
            self._cleanup_done = threading.Event()
            self._cleanup_done.set()  # initially "done" (no cleanup pending)

            self.step = 0

            # Collect all trajs during one step, to calculate partial rate.
            # Add when trainer get trajs from buf, clear when pause. Should have no competition.
            self._this_step_traj: list[Trajectory] = []
            self._dropped_count = 0

            # Original None. If any thread encounter an error, pass it to trainer via this.
            self._fatal_error: Optional[BaseException] = None

            # One policy + guard per data source so sources keep exact step
            # proportions and cannot starve each other or violate staleness bounds.
            stale_steps = int(config.fully_async.stale_steps)
            self._staleness_guards = {
                ds_index: StalenessGuard(
                    batch_size=batch_size,
                    stale_steps=stale_steps,
                    capacity=batch_size * (1 + stale_steps),
                    is_stopped=self.is_stopped,
                )
                for ds_index, batch_size in self._groups_per_step_by_ds.items()
            }
            if len(self._staleness_guards) == 1:
                self._staleness = self._staleness_guards[0]

            # Background thread that continuously scans traj_queue for complete groups
            self._collector_thread = threading.Thread(target=self._collect_groups_loop, daemon=True)

    @property
    def _policy(self) -> Optional["WindowPolicy"]:
        """Single-data-source window policy accessor (backward compatible)."""
        return self._policies.get(0)

    @_policy.setter
    def _policy(self, policy: Optional["WindowPolicy"]) -> None:
        if policy is None:
            self._policies.pop(0, None)
        else:
            self._policies[0] = policy

    def _will_collect(self, group: dict) -> bool:
        """Collection gate. Runs under TrajQueue's lock, so it must not take the guard's lock."""
        if any(traj.status == TrajectoryStatus.ABORTED or traj.is_eval for traj in group.values()):
            return False
        first = next(iter(group.values()))
        return self._staleness_guards[first.ds_index].may_collect(
            self._policies[first.ds_index], first.prompt_id
        )

    def _find_ds_for_prompt(self, prompt_id: str) -> Optional[int]:
        """Return the ds_index whose StalenessGuard tracks ``prompt_id``, or None."""
        for ds_index, guard in self._staleness_guards.items():
            if guard.has_entry(prompt_id):
                return ds_index
        return None

    def on_step_trained(self, prompt_ids) -> None:
        """Free the step's slots; call even if training failed."""
        if len(self._staleness_guards) == 1:
            self._staleness_guards[0].mark_trained(prompt_ids)
            return
        by_ds: dict[int, list[str]] = defaultdict(list)
        for pid in prompt_ids:
            ds_index = self._find_ds_for_prompt(pid)
            if ds_index is None:
                raise KeyError(pid)
            by_ds[ds_index].append(pid)
        for ds_index, pids in by_ds.items():
            self._staleness_guards[ds_index].mark_trained(pids)

    def _need_eval(self, step: int) -> bool:
        """Whether this rollout round should co-dispatch eval.

        The first and last steps always do, plus every ``eval.interval`` steps.
        """
        interval = int(self.config.rollout.eval.interval)
        return interval > 0 and (step % interval == 0 or step == self.config.total_steps or step == 1)

    def _trigger_eval_generation(self, step, task_set, ds_index: int):
        """Call agenticflow to generate the whole eval set of a specific data source."""
        datasource = RolloutDataSource(
            self.config.data_sources[ds_index], self.config, ds_index=ds_index, is_eval=True
        )
        datasource.step = step  # eval get() takes no step; without this ids all say step0
        traj_groups = datasource.get(len(datasource))
        for traj_group in traj_groups:
            task = asyncio.create_task(self.agentflow.generate(traj_group.trajectories))
            task_set.add(task)
            task.add_done_callback(task_set.discard)
        return traj_groups

    async def _take_multi_ds_batch(self, step: int) -> list[TrajectoryGroup]:
        """Concurrently take each data source's quota from its own StalenessGuard."""
        ds_indices = [
            ds_index for ds_index in self._staleness_guards
            if self._groups_per_step_by_ds[ds_index] > 0
        ]
        if not ds_indices:
            return []
        cancel_event = threading.Event()
        tasks = [
            asyncio.create_task(
                asyncio.to_thread(
                    self._staleness_guards[ds_index].take_batch,
                    self._groups_per_step_by_ds[ds_index],
                    self.timeout,
                    cancel_event,
                )
            )
            for ds_index in ds_indices
        ]
        try:
            per_ds_groups = await asyncio.gather(*tasks)
        except BaseException:
            cancel_event.set()
            for guard in self._staleness_guards.values():
                guard.notify()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

        missing = [
            ds_index for ds_index, ds_groups in zip(ds_indices, per_ds_groups)
            if not ds_groups
        ]
        if missing:
            self._check_error()
            if self.is_stopped():
                return []
            raise TimeoutError(
                f"[staleness] step {step}: ds{missing[0]} no schedulable batch within {self.timeout}s; "
                "a group due by its train-by version never became ready")
        return [g for ds_groups in per_ds_groups for g in ds_groups]

    async def __call__(
        self,
        step: int,
    ) -> list[TrajectoryGroup]:
        """Execute rollout based on configured sampler."""
        num_oversample = self.config.rollout.sampler.num_oversample

        if self.is_fully_async:
            # fully_async runs rollout in a background thread; skip in-round eval
            # to avoid contending with it for the shared inference engine.
            # Take each data source's quota without letting any group miss its train-by version.
            if len(self._staleness_guards) == 1:
                ds_index, guard = next(iter(self._staleness_guards.items()))
                target = self._groups_per_step_by_ds[ds_index]
                groups = guard.take_batch(target=target, timeout=self.timeout) if target > 0 else []
                if target > 0 and not groups:
                    self._check_error()
                    if self.is_stopped():
                        return []
                    # Never hand the trainer an empty batch.
                    raise TimeoutError(
                        f"[staleness] step {step}: no schedulable batch within {self.timeout}s; "
                        "a group due by its train-by version never became ready")
            else:
                groups = await self._take_multi_ds_batch(step)
            self._this_step_traj.extend(t for g in groups for t in g.trajectories)
            return groups
        elif self.config.rollout.sampler.name == "dynamic":
            logger.info("[step %d] Rollout sampler=%s", step, self.config.rollout.sampler.name)
            return await asyncio.wait_for(
                self.dynamic_rollout(num_oversample, step),
                timeout=self.timeout,
            )
        raise ValueError(f"Unknown sampler: {self.config.rollout.sampler.name}")

    def is_paused(self) -> bool:
        """Whether the rollout loop is currently paused."""
        return not self._run_gate.is_set()

    def is_stopped(self) -> bool:
        """Whether the rollout loop has been stopped."""
        return self._stopped

    def wait_if_paused(self) -> bool:
        """Block until resumed or stopped (called from producer thread).

        Returns False if stopped (producer should exit).
        """
        if self._stopped:
            return False
        self._run_gate.wait()
        return not self._stopped

    def pause(self) -> None:
        """Pause rollout loop and block until cleanup completes."""
        self._cleanup_done.clear()
        self._check_error()  # check before wait
        self._run_gate.clear()
        self._cleanup_done.wait()
        self._check_error()  # check before return
        self._flush_rollout_metrics()

    def _flush_rollout_metrics(self) -> None:
        """Report accumulated rollout metrics for the current step (fully async only)."""
        # Finished groups waiting for the trainer.
        metrics = {
            'rollout/ready_groups': sum(g.size for g in self._staleness_guards.values()),
            'rollout/filter_drop': self._dropped_count,
        }
        if len(self._staleness_guards) > 1:
            for ds_index, guard in self._staleness_guards.items():
                metrics[f'rollout_per_ds/ds{ds_index}_ready_groups'] = guard.size
        self._dropped_count = 0
        if self._this_step_traj:
            metrics['rollout/partial_ratio'] = self.calculate_partial_ratio(self._this_step_traj)
            metrics['rollout/partial_span_max'] = self.calculate_max_partial_span(self._this_step_traj)
            metrics.update(self.calculate_staleness(self._this_step_traj))
            self._this_step_traj = []

        if self.metrics.get(self.step):
            rollout_metrics = {k: v for k, v in self.metrics[self.step].items()
                               if k.startswith(_TRACKED_PREFIXES)}
            metrics.update(rollout_metrics)

        if metrics:
            logger.info("[step %d] rollout metrics: %s", self.step, metrics)
            track(metrics, self.step)

    def snapshot_trainable_groups(self) -> list[TrajectoryGroup]:
        """Copy of the ready groups across all data sources, for Trainer.save_ckpt."""
        groups: list[TrajectoryGroup] = []
        for guard in self._staleness_guards.values():
            groups.extend(guard.snapshot_ready())
        return groups

    def resume(self) -> None:
        """Resume rollout loop. Advances step (new weight version)."""
        self.step += 1
        for guard in self._staleness_guards.values():
            guard.start_step(self.step)
        self._run_gate.set()

    def stop(self) -> None:
        """Stop rollout loop, signaling exit."""
        self._stopped = True
        self._run_gate.set()  # unblock any paused producer
        for guard in self._staleness_guards.values():
            guard.notify()

    def _set_fatal_error(self, exc: BaseException) -> None:
        """Called by any background thread on crash. Unblocks all waiting points."""
        self._fatal_error = exc
        self._stopped = True
        self._run_gate.set()
        self._cleanup_done.set()
        for guard in self._staleness_guards.values():
            guard.notify()

    def _check_error(self) -> None:
        """Called by main thread to re-raise background thread errors."""
        if self._fatal_error:
            raise RuntimeError("Background thread crashed") from self._fatal_error

    def _note_first_version(self, trajectories) -> None:
        """Report the group's first-token version to its data source's guard."""
        if not trajectories:
            return
        versions = [t.start_rollout_weight_version for t in trajectories
                    if t.start_rollout_weight_version is not None and t.start_rollout_weight_version >= 0]
        if versions:
            first = trajectories[0]
            self._staleness_guards[first.ds_index].note_first_version(first.prompt_id, min(versions))

    def _collect_groups_loop(self) -> None:
        """Background thread: move complete, filtered groups from traj_queue to their guard."""
        logger.info("[fully_async] _collect_groups_loop started")
        try:
            while not self._stopped:
                group = self.traj_queue.wait_for_group(timeout=0.9, will_collect=self._will_collect)
                if group is None:
                    continue

                prompt_id = group.prompt_id
                ds_index = group.trajectories[0].ds_index

                # Pre-process (filter, metrics)
                group = self._pre_process(group, self.step)
                if group is None:
                    self._dropped_count += 1
                    self._staleness_guards[ds_index].drop(prompt_id)
                    continue

                self._note_first_version(group.trajectories)
                self._staleness_guards[ds_index].mark_ready(prompt_id, group)
        except Exception as e:
            self._set_fatal_error(e)

    async def rollout_loop(self) -> None:
        """Continuously dispatch groups across all data sources; _collect_groups_loop collects them."""
        running_tasks: set = set()
        self._policies = {
            ds_index: create_strategy(_DSConfigView(self.config, ds_index))
            for ds_index in self._staleness_guards
        }
        # resume() starts every later step.
        for guard in self._staleness_guards.values():
            guard.start_step(self.step)
        self._admit_restored_groups()

        logger.info("[fully_async] rollout_loop started at step=%d", self.step)

        # Start the collector thread
        self._collector_thread.start()

        try:
            while not self._stopped:
                if self.is_paused():
                    await self._cleanup(running_tasks, self.step, wait=not self.config.rollout.partial)
                    running_tasks = set()
                    self._cleanup_done.set()

                    # wait here until resume, and then return true. return false when stop, so break
                    if not self.wait_if_paused():
                        break

                for ds_index, guard in self._staleness_guards.items():
                    dispatch_count = guard.dispatch_budget(self._policies[ds_index])
                    # Called even with 0: put-back groups go out regardless.
                    self._trigger_generation(dispatch_count, self.step, running_tasks, ds_index=ds_index)

                # Sleep briefly to avoid busy-spinning; the collector thread handles queue draining
                await asyncio.sleep(1.0)

        except Exception as e:
            logger.exception("[fully_async] rollout_loop encountered an error")
            self._set_fatal_error(e)
        finally:
            await self._cleanup(running_tasks, self.step)
            logger.info("[fully_async] rollout_loop exited at step=%d", self.step)

    def _admit_restored_groups(self) -> None:
        """Admit groups restored from a checkpoint, so each dispatch budget counts them."""
        for ds_index, datasource in enumerate(self.datasources):
            guard = self._staleness_guards[ds_index]
            for group in datasource.buffer:
                guard.admit(group.prompt_id)

    def _trigger_generation(self, num, step, task_set, ds_index: int):
        """Start ``num`` new groups; in fully-async mode put-back groups go out first."""
        datasource = self.datasources[ds_index]
        if not self._staleness_guards:
            traj_groups = datasource.get(num, step)
        else:
            # Put-back groups already hold a slot; admit() ignores them.
            guard = self._staleness_guards[ds_index]
            traj_groups = datasource.get(datasource.get_buffer_length() + num, step)
            for traj_group in traj_groups:
                guard.admit(traj_group.prompt_id)
        for traj_group in traj_groups:
            task = asyncio.create_task(self.agentflow.generate(traj_group.trajectories))
            task_set.add(task)
            task.add_done_callback(task_set.discard)
        return traj_groups

    async def _pop_group(self):
        """try to pop a group from traj_queue"""
        group = self.traj_queue.pop_group()
        if group:
            return group
        else:
            return await asyncio.to_thread(self.traj_queue.wait_for_group, timeout=5.0)

    def calculate_partial_ratio(
        self,
        trajectories: list[Trajectory],
    ) -> float:
        """Calculate the ratio of trajectories whose rollout crossed weight versions."""
        if not trajectories:
            return 0.0

        count = 0
        for traj in trajectories:
            start, end = traj.start_rollout_weight_version, traj.end_rollout_weight_version
            if start != -1 and end != start:
                count += 1
        return count / len(trajectories)

    def calculate_max_partial_span(
        self,
        trajectories: list[Trajectory],
    ) -> int:
        """Calculate the maximum weight version span across all trajectories."""
        max_span = 0
        for traj in trajectories:
            start, end = traj.start_rollout_weight_version, traj.end_rollout_weight_version
            if start != -1:
                max_span = max(max_span, end - start)
        return max_span

    def calculate_staleness(self, trajectories: list[Trajectory]) -> dict[str, float]:
        """Staleness = self.step - start_rollout_weight_version; -1 versions counted separately."""
        spans = [
            self.step - t.start_rollout_weight_version
            for t in trajectories
            if t.start_rollout_weight_version >= 0
        ]
        metrics: dict[str, float] = {
            'rollout/staleness_missing_version': float(len(trajectories) - len(spans)),
        }
        if not spans:
            return metrics
        metrics['rollout/staleness_max'] = float(max(spans))
        metrics['rollout/staleness_mean'] = sum(spans) / len(spans)
        limit = float(self.config.fully_async.stale_steps)
        metrics['rollout/staleness_over_limit'] = sum(1 for s in spans if s > limit) / len(spans)
        return metrics

    def _stat_metrics(self, traj_group: TrajectoryGroup, step):
        """Accumulate rollout metrics for the given step across multiple trajectory groups.

        ``rollout/*`` always covers the whole batch. With more than one data source
        configured, each source additionally reports ``rollout_per_ds/ds{ds_index}_*``.
        """
        if any(t.status == TrajectoryStatus.FAILED for t in traj_group.trajectories):
            return

        # Initialize metrics for this step (and free memory from previous steps).
        # Raw accumulators live at the top level; "per_ds" holds one bucket per source.
        if step not in self.metrics:
            self.metrics = {step: {**_ds_bucket(), "per_ds": {}}}
        metrics = self.metrics[step]

        _accumulate_ds_metrics(metrics, traj_group, self.config.data_sources)

        # Summary keys are recomputed from the accumulators on every group.
        metrics.update(_summary_metrics(metrics, "rollout/"))
        n = len(metrics["rewards"])
        if n > 0:
            metrics["rollout/prompt_length_mean"] = sum(metrics["prompt_length"]) / n
            metrics["rollout/prompt_length_max"]  = max(metrics["prompt_length"])
            metrics["rollout/prompt_length_min"]  = min(metrics["prompt_length"])
        metrics["rollout/completed_count"] = n

        # Per-data-source breakdown; with a single source it only duplicates rollout/*.
        if len(self.config.data_sources) > 1 and traj_group.trajectories:
            # Every trajectory of a prompt group shares one data source, so the whole
            # group folds into a single bucket.
            per_ds = metrics["per_ds"]
            bucket = per_ds.setdefault(traj_group.trajectories[0].ds_index, _ds_bucket())
            _accumulate_ds_metrics(bucket, traj_group, self.config.data_sources)
            for ds_index, ds_bucket in sorted(per_ds.items()):
                metrics.update(_summary_metrics(ds_bucket, f"rollout_per_ds/ds{ds_index}_"))

    async def dynamic_rollout(
        self,
        num_oversample: int,
        step: int,
    ) -> list[TrajectoryGroup]:
        """
        Dynamic sampling with multi-data-source support.

        Launches generation tasks from all data sources concurrently,
        each contributing its own num_prompts_per_step share.
        Refill only targets data sources that haven't met their quota.
        """
        accepted_groups: list[TrajectoryGroup] = []
        overflow_groups: list[TrajectoryGroup] = []
        running_tasks = set()
        dropped_count = 0
        refill_count = 0
        running_count = 0
        rollout_version_mismatch_ratio = 0.0
        max_partial_span = 0
        refill_ratio = self.config.rollout.sampler.refill_ratio
        max_refill_count = self.config.rollout.sampler.max_refill_count

        # Per-data-source tracking
        ds_targets: dict[int, int] = {}
        ds_accepted: dict[int, int] = {}
        ds_running: dict[int, int] = {}

        # Initial trigger: dispatch from each data source, plus its eval set on an eval round
        need_eval = self._need_eval(step)
        eval_targets: dict[int, int] = {}
        eval_accepted: dict[int, int] = {}
        for ds_index, ds_cfg in enumerate(self.config.data_sources):
            ds_target = int(ds_cfg.num_prompts_per_step)
            ds_targets[ds_index] = ds_target
            ds_accepted[ds_index] = 0
            ds_running[ds_index] = 0
            ds_num = ds_target + num_oversample
            self._trigger_generation(ds_num, step, running_tasks, ds_index)
            ds_running[ds_index] += ds_num

            if need_eval and ds_cfg.dataset.eval_prompt_data_path:
                eval_dispatched = self._trigger_eval_generation(step, running_tasks, ds_index)
                eval_targets[ds_index] = len(eval_dispatched)
                eval_accepted[ds_index] = 0
        eval_traj_groups: list[TrajectoryGroup] = []

        try:
            while (any(ds_accepted[i] < ds_targets[i] for i in ds_targets)
                   or any(eval_accepted[i] < eval_targets[i] for i in eval_targets)):
                # 1. check if need to refill — only training sources under quota
                for ds_index in ds_targets:
                    ds_need = ds_targets[ds_index] - ds_accepted[ds_index] - ds_running[ds_index]
                    if ds_need > 0:
                        ds_refill = int(min(ds_need * refill_ratio, max_refill_count - refill_count))
                        if ds_refill > 0:
                            self._trigger_generation(ds_refill, step, running_tasks, ds_index)
                            ds_running[ds_index] += ds_refill
                            refill_count += ds_refill
                running_count = sum(ds_running.values())

                # 2. pop group from traj_queue (training or eval)
                group = await self._pop_group()
                if not group:
                    if running_count == 0 and sum(eval_accepted.values()) == sum(eval_targets.values()):
                        raise OverflowError("no more trajectory left to rollout")
                    logger.info("no group popped, continue, running_count: %d", running_count)
                    continue

                # 3. route eval groups out of the training batch
                if group.trajectories[0].is_eval:
                    eval_traj_groups.append(group)
                    eval_ds = group.trajectories[0].ds_index
                    eval_accepted[eval_ds] = eval_accepted.get(eval_ds, 0) + 1
                    continue

                ds_index = group.trajectories[0].ds_index
                ds_running[ds_index] -= 1
                # 4. pre_process training group
                group = self._pre_process(group, step)
                if group:
                    if ds_accepted[ds_index] < ds_targets[ds_index]:
                        logger.info("[step %d] add %s to accepted_groups.", step, group.prompt_id)
                        accepted_groups.append(group)
                        ds_accepted[ds_index] += 1
                    else:
                        logger.info("[step %d] ds[%d] already met quota, overflow %s.", step, ds_index, group.prompt_id)
                        overflow_groups.append(group)
                else:
                    dropped_count += 1
                logger.info("[step %d] dropped is %d, refilled is %d accepted is %d running is %d",
                            step, dropped_count, refill_count, len(accepted_groups), sum(ds_running.values()))

            trajectories = [t for g in accepted_groups for t in g.trajectories]
            trajectory_ids = [t.trajectory_id for t in trajectories]
            rollout_version_mismatch_ratio = self.calculate_partial_ratio(trajectories)
            max_partial_span = self.calculate_max_partial_span(trajectories)
            logger.info(
                "[step %d] dynamic_rollout: accepted %d trajectories, "
                "rollout_version_switch_ratio: %.2f max_partial_span: %d",
                step, len(trajectory_ids), rollout_version_mismatch_ratio, max_partial_span,
            )
            # 5. compute + report eval metrics from the collected eval groups
            if need_eval:
                eval_metrics = eval_utils.compute_eval_metrics(eval_traj_groups)
                if eval_metrics:
                    track(eval_metrics, step)
                    logger.info("[eval] step=%d %s", step, eval_metrics)
            return accepted_groups
        except Exception as e:
            logger.error("[step %d] dynamic_rollout failed: %s", step, e)
            raise
        finally:
            # only send the metrics needed, other type of data like list will got an mlflow exception
            metrics = {
                'rollout/filter_drop': dropped_count,
                'rollout/filter_refill': refill_count,
                'rollout/partial_ratio': rollout_version_mismatch_ratio,
                'rollout/partial_span_max': max_partial_span,
            }
            if self.metrics.get(step):
                rollout_metrics = {k: v for k, v in self.metrics[step].items()
                                   if k.startswith(_TRACKED_PREFIXES)}
                metrics.update(rollout_metrics)
            logger.info("[step %d] rollout metrics: %s", step, metrics)
            track(metrics, step)
            await self._cleanup(running_tasks, step, overflow_groups)


    async def _cleanup(self, running_tasks, step, overflow_groups: list = None, wait=False):
        """Cleanup running tasks.

        Behavior depends on wait and partial settings:
        - wait=True (partial=False): wait for all tasks to complete, then drain queue
          and restore complete groups to datasource to avoid wasting computed results.
        - wait=False (partial=True): cancel running tasks immediately, then drain queue
          and restore complete groups to datasource for reuse in the next step.
        - wait=False (partial=False): cancel running tasks and discard all remaining
          data (used in final cleanup or non-fully-async paths).
        """
        active_tasks = list(running_tasks)
        if wait:
            # In fully async mode, when partial=false, data is not discarded.
            # Instead, synchronously wait for the task to finish.
            logger.info("[step %d] cleanup: waiting for %d running tasks to complete", step, len(active_tasks))
            await asyncio.gather(*active_tasks, return_exceptions=True)
        else:
            for t in active_tasks:
                t.cancel()
            await asyncio.gather(*active_tasks, return_exceptions=True)
            await self.agentflow.abort()

        # Drain remaining items from queue
        remaining_items = []
        if overflow_groups:
            for g in overflow_groups:
                remaining_items.extend(g.trajectories)
        while not self.traj_queue.is_empty():
            item = self.traj_queue.pop_all()
            if item is not None:
                remaining_items.extend(item)

        logger.info("[step %d] cleanup: drained %d remaining trajectories from queue", step, len(remaining_items))
        # Drop eval trajectories: restoring them would feed the eval set into training.
        remaining_items = [t for t in remaining_items if not t.is_eval]
        # Handle partial rollout items
        if (self.config.rollout.partial or wait) and remaining_items:
            # group trajectories by prompt_id for datasource.add()
            groups_dict = defaultdict(list)
            complete_groups_by_ds: dict[int, list[TrajectoryGroup]] = defaultdict(list)
            incomplete_count = 0
            dropped_by_ds: dict[int, set[str]] = defaultdict(set)
            for traj in remaining_items:
                groups_dict[traj.prompt_id].append(traj)
            for prompt_id, trajs in groups_dict.items():
                ds_index = trajs[0].ds_index
                if any(traj.ds_index != ds_index for traj in trajs):
                    raise ValueError(f"mixed ds_index in prompt group {prompt_id}")
                expected_size = int(self.config.data_sources[ds_index].num_trajectories_per_prompt)
                if len(trajs) == expected_size:
                    complete_groups_by_ds[ds_index].append(TrajectoryGroup(prompt_id=prompt_id, trajectories=trajs))
                else:
                    incomplete_count += len(trajs)
                    dropped_by_ds[ds_index].add(prompt_id)
                    logger.warning(
                        "[step %d] cleanup: dropping incomplete group %s (%d/%d trajectories)",
                        step, prompt_id, len(trajs), expected_size,
                    )
            restored_count = 0
            restored_group_count = 0
            for ds_index, complete_groups in complete_groups_by_ds.items():
                self.datasources[ds_index].add(complete_groups)
                restored_group_count += len(complete_groups)
                restored_count += sum(len(g.trajectories) for g in complete_groups)
                if self._staleness_guards:
                    for g in complete_groups:
                        self._note_first_version(g.trajectories)
            logger.info("[step %d] cleanup: restored %d partial rollout groups (%d trajectories) to buffer",
                        step, restored_group_count, restored_count)
            metrics = {
                'rollout/partial_restored_count': restored_count,
                'rollout/partial_dropped_incomplete_count': incomplete_count,
            }
            track(metrics, step)
            # Free the slots of discarded groups only.
            if self._staleness_guards:
                for ds_index, prompt_ids in dropped_by_ds.items():
                    for prompt_id in prompt_ids:
                        self._staleness_guards[ds_index].drop(prompt_id)

    def _pre_process(self, traj_group: TrajectoryGroup, step) -> TrajectoryGroup | None:
        """Collect metrics for a TrajectoryGroup and apply the data filter.

        Raises ValueError if a surviving trajectory is FAILED, because dirty
        trajectories lead to wrong gradients. Configure ``rollout.filter.status``
        to drop such groups instead.
        """
        self._stat_metrics(traj_group, step)
        processed_traj_group = self.data_filter.apply(traj_group)
        if processed_traj_group:
            for traj in processed_traj_group.trajectories:
                if traj.status == TrajectoryStatus.FAILED:
                    logger.warning("preprocess failed by dirty traj: %s", traj.trajectory_id)
                    raise ValueError(f"preprocess failed by dirty traj: {traj.trajectory_id}")
        return processed_traj_group


# ---------------------------------------------------------------------------
# Staleness guard for fully-async scheduling.
#
# Each group must be trained by train_by = first-token version + stale_steps (before its
# first token, the current version stands in). Invariant, kept at dispatch and batch take:
#     for every train-by version d:  groups due by d <= training slots left until d
# One lock; view() is a snapshot rebuilt under it, readable without the lock.
# ---------------------------------------------------------------------------

PENDING = "pending"  # admitted: generating, or restored and waiting to be re-dispatched
READY = "ready"  # complete and filtered, waiting for the trainer
PULLED = "pulled"  # handed to the trainer, not trained yet


class StalenessInfeasible(RuntimeError):
    """Raised when untrained groups no longer fit before their train-by version."""


@dataclass(frozen=True)
class View:
    """Immutable scheduling snapshot for policies."""

    capacity: int  # B * (1 + stale_steps)
    remaining: int  # batch slots left in the current step
    in_flight: int  # admitted, not collected
    ready: int  # collected, not taken
    pulled: int  # taken, not trained
    untrained: int  # in_flight + ready
    min_uncollected_seq: Optional[int]  # oldest admitted-not-collected sequence
    next_seq: int  # sequence number the next new group would get


class WindowPolicy:
    """Stateless dispatch/collection policy."""

    def __init__(self, config):
        batch_size = int(config.data_sources[0].num_prompts_per_step)
        self.batch_size = batch_size
        self.capacity = int(batch_size * (1 + float(config.fully_async.stale_steps)))

    def max_dispatch(self, view: View) -> int:
        """Groups to dispatch now."""
        return max(0, view.capacity - view.in_flight - view.ready - view.pulled)

    def may_collect(self, view: View, seq: int) -> bool:
        """Whether a finished group may be collected."""
        return True


@dataclass
class Entry:
    prompt_id: str
    train_by: int
    seq: int
    state: str = PENDING
    group: object = None
    first_version: Optional[int] = None  # version of the first token; None = no token yet


class StalenessGuard:
    """Admission ledger, ready store and batch selection, under one lock."""

    def __init__(
        self,
        batch_size: int,
        stale_steps: int,
        capacity: int,
        is_stopped: Callable[[], bool],
    ):
        self.batch_size = int(batch_size)
        self.stale_steps = int(stale_steps)
        self.capacity = int(capacity)
        self._is_stopped = is_stopped
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._entries: dict[str, Entry] = {}
        self._next_seq = 0
        self._remaining = 0  # slots left in the current step
        self._now_version = 0
        self._view_fast = self._build_view_locked()

    # -- introspection -----------------------------------------------------

    @property
    def size(self) -> int:
        """Ready groups waiting for the trainer."""
        return self._view_fast.ready

    def has_entry(self, prompt_id: str) -> bool:
        """Whether ``prompt_id`` is currently tracked by this guard."""
        with self._lock:
            return prompt_id in self._entries

    def notify(self) -> None:
        """Wake waiters (e.g. after stop or sibling cancellation)."""
        with self._cond:
            self._cond.notify_all()

    def train_by_of(self, prompt_id: str) -> Optional[int]:
        with self._lock:
            entry = self._entries.get(prompt_id)
            return entry.train_by if entry else None

    def view(self) -> View:
        """Latest snapshot; no lock needed."""
        return self._view_fast

    def snapshot_ready(self) -> list:
        """Ready groups, earliest train-by first."""
        with self._lock:
            entries = [e for e in self._entries.values() if e.state == READY]
            entries.sort(key=self._sort_key)
            return [e.group for e in entries]

    # -- policy gates ------------------------------------------------------

    def dispatch_budget(self, policy: WindowPolicy) -> int:
        """Policy's request, capped by slots left before now + stale_steps."""
        view = self.view()
        want = int(policy.max_dispatch(view))
        slack = view.remaining + self.stale_steps * self.batch_size - view.untrained
        return max(0, min(want, slack))

    def may_collect(self, policy: WindowPolicy, prompt_id: str) -> bool:
        """Lock-free: called under TrajQueue's lock."""
        return policy.may_collect(self.view(), self._entries[prompt_id].seq)

    # -- step lifecycle ----------------------------------------------------

    def start_step(self, version: int) -> None:
        """New step: set the version and B free slots."""
        with self._cond:
            self._remaining = self.batch_size
            self._now_version = version
            for entry in self._entries.values():
                if entry.first_version is None:
                    entry.train_by = version + self.stale_steps
            self._refresh_view_locked()
            self._cond.notify_all()

    def admit(self, prompt_id: str) -> None:
        """Register a dispatched group; a re-dispatched one keeps its entry."""
        with self._cond:
            if prompt_id in self._entries:
                return
            self._entries[prompt_id] = Entry(prompt_id, self._now_version + self.stale_steps, self._next_seq)
            self._next_seq += 1
            self._refresh_view_locked()

    def note_first_version(self, prompt_id: str, version: int) -> None:
        """Fix train-by from the first token's version; only the first call counts."""
        with self._cond:
            entry = self._entries.get(prompt_id)
            if entry is None or entry.first_version is not None:
                return
            entry.first_version = version
            entry.train_by = version + self.stale_steps
            self._refresh_view_locked()
            self._cond.notify_all()

    def mark_ready(self, prompt_id: str, group) -> None:
        with self._cond:
            entry = self._entries[prompt_id]
            entry.group = group
            entry.state = READY
            self._refresh_view_locked()
            self._cond.notify_all()

    def drop(self, prompt_id: str) -> None:
        """Remove a group that will not be trained."""
        with self._cond:
            del self._entries[prompt_id]
            self._refresh_view_locked()
            self._cond.notify_all()

    def take_batch(
        self,
        target: int,
        timeout: float,
        cancel_event: Optional[threading.Event] = None,
    ) -> list:
        """Wait for ``target`` groups that keep every train-by; [] on timeout, stop, or cancel."""
        timeout_at = time.monotonic() + timeout
        with self._cond:
            while True:
                if self._is_stopped() or (cancel_event is not None and cancel_event.is_set()):
                    return []
                picked = self._try_take_locked(target)
                if picked is not None:
                    return [e.group for e in picked]
                left = timeout_at - time.monotonic()
                if left <= 0:
                    return []
                self._cond.wait(min(left, 1.0))

    def mark_trained(self, prompt_ids) -> None:
        with self._cond:
            for pid in prompt_ids:
                del self._entries[pid]
            self._refresh_view_locked()
            self._cond.notify_all()

    # -- internals (lock held) ---------------------------------------------

    def _build_view_locked(self) -> View:
        pending = ready = pulled = 0
        min_seq = None
        for entry in self._entries.values():
            if entry.state == PENDING:
                pending += 1
                if min_seq is None or entry.seq < min_seq:
                    min_seq = entry.seq
            elif entry.state == READY:
                ready += 1
            elif entry.state == PULLED:
                pulled += 1
        return View(
            capacity=self.capacity,
            remaining=self._remaining,
            in_flight=pending,
            ready=ready,
            pulled=pulled,
            untrained=pending + ready,
            min_uncollected_seq=min_seq,
            next_seq=self._next_seq,
        )

    def _refresh_view_locked(self) -> None:
        self._view_fast = self._build_view_locked()

    @staticmethod
    def _tiebreak(prompt_id: str):
        """(epoch, prompt index) from ``epoch{e}_step{s}_ds{d}_prompt{n}``: dataset order."""
        return (
            int(prompt_id.split("epoch")[1].split("_")[0]),
            int(prompt_id.split("prompt")[1]),
        )

    def _sort_key(self, entry: Entry):
        return (entry.train_by, self._tiebreak(entry.prompt_id))

    def _try_take_locked(self, target: int) -> Optional[list[Entry]]:
        """Take ``target`` ready groups if no train-by would be missed, else None."""
        horizon = self.stale_steps + 1
        counts = [0] * horizon
        ready: list[Entry] = []
        for entry in self._entries.values():
            if entry.state in (PENDING, READY):
                offset = entry.train_by - self._now_version
                if offset < 0:
                    raise StalenessInfeasible(
                        f"{entry.prompt_id} train_by {entry.train_by} < current version "
                        f"{self._now_version}"
                    )
                counts[offset] += 1
            if entry.state == READY:
                ready.append(entry)
        ready.sort(key=self._sort_key)
        remaining = self._remaining

        # Already infeasible: waiting cannot fix it.
        total = 0
        for o in range(horizon):
            total += counts[o]
            slots = remaining + o * self.batch_size
            if total > slots:
                raise StalenessInfeasible(
                    f"step {self._now_version}: {total - slots} more untrained groups "
                    f"({total}) than training slots ({slots}) before train-by version "
                    f"{self._now_version + o}")

        if len(ready) < target:
            return None

        # Earliest train-by first is optimal: if it fails, every choice fails.
        picked: list[Entry] = ready[:target]

        picked_per_offset = [0] * horizon
        for entry in picked:
            picked_per_offset[entry.train_by - self._now_version] += 1
        total = 0
        for o in range(horizon):
            total += counts[o] - picked_per_offset[o]
            if total > (remaining - target) + o * self.batch_size:
                return None  # would miss a train-by: wait

        for entry in picked:
            entry.state = PULLED
        self._remaining -= target
        self._refresh_view_locked()
        return picked

# Window policies. To add one: subclass WindowPolicy, decorate with
# @register_sliding_window_strategy("name"), select it via fully_async.sliding_window.


@register_sliding_window_strategy("no-window")
class NoWindowPolicy(WindowPolicy):
    """Capacity only."""


@register_sliding_window_strategy("window-gated")
class WindowGatedPolicy(WindowPolicy):
    """Capacity plus a dispatch window of C sequence numbers."""

    def __init__(self, config):
        super().__init__(config)
        self.window = self.capacity

    def max_dispatch(self, view: View) -> int:
        capacity = super().max_dispatch(view)
        anchor = view.min_uncollected_seq
        if anchor is None:
            anchor = view.next_seq
        return max(0, min(capacity, anchor + self.window - view.next_seq))


@register_sliding_window_strategy("windowed-fifo")
class WindowedFifoPolicy(WindowPolicy):
    """Capacity; collect only the oldest B sequence numbers."""

    def __init__(self, config):
        super().__init__(config)
        self.window = self.batch_size

    def may_collect(self, view: View, seq: int) -> bool:
        anchor = view.min_uncollected_seq
        if anchor is None:
            return True
        return (seq - anchor) < self.window


class _DSConfigView:
    """Lightweight config proxy exposing a single ``data_sources[0]`` entry."""

    def __init__(self, config, ds_index: int):
        self._config = config
        self.data_sources = [config.data_sources[ds_index]]

    def __getattr__(self, name: str):
        return getattr(self._config, name)


def create_strategy(config) -> WindowPolicy:
    """Factory: instantiate a policy by config name."""
    name = config.fully_async.sliding_window
    if name not in SLIDING_WINDOW_STRATEGY_REGISTRY:
        raise ValueError(
            f"Unknown sliding_window strategy '{name}'. "
            f"Available: {list_sliding_window_strategies()}"
        )
    return get_sliding_window_strategy(name)(config)
