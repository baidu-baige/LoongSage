"""Unit tests for RolloutSampler pause/collector synchronization and Trainer fixes.

Stubs ray/megatron/sglang/tracking in ``setup_module`` and restores ``sys.modules``
in ``teardown_module`` so tests run in lightweight environments (e.g. py3.12).
"""

import asyncio
import sys
import threading
import time
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
from omegaconf import OmegaConf

_MISSING = object()
_ORIGINAL_SYS_MODULES: dict[str, object] = {}
_ORIGINAL_PARENT_ATTRS: list[tuple[object, str, object]] = []

RolloutSampler = None
Trajectory = None
TrajectoryGroup = None
TrajectoryStatus = None
Trainer = None
Mode = None
_TRACKED_CALLS: list[tuple[dict, int]] = []


def _stub(name: str, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


def _forget_module(name: str) -> None:
    sys.modules.pop(name, None)
    parent_name, _, attribute = name.rpartition(".")
    parent = sys.modules.get(parent_name)
    if parent is not None and hasattr(parent, attribute):
        delattr(parent, attribute)


def setup_module(module):
    global RolloutSampler, Trajectory, TrajectoryGroup, TrajectoryStatus, Trainer, Mode

    stub_names = [
        "ray",
        "hydra",
        "coda.utils.tracking",
        "coda.agentflow.agent_worker",
        "coda.agentflow.agent_flow",
        "coda.data_factory.data_source",
        "coda.data_factory.data_processor",
        "coda.resource_scheduler",
        "coda.controller.train_manager",
        "coda.controller.rollout_manager",
        "coda.controller.teacher_manager",
        "coda.controller.sft_sampler",
        "coda.controller.rollout_sampler",
        "coda.controller.trainer",
        "coda.controller",
    ]
    _ORIGINAL_SYS_MODULES.clear()
    _ORIGINAL_PARENT_ATTRS.clear()
    for name in stub_names:
        _ORIGINAL_SYS_MODULES[name] = sys.modules.get(name, _MISSING)
        parent_name, _, attr = name.rpartition(".")
        if parent_name:
            parent = sys.modules.get(parent_name)
            if parent is not None:
                _ORIGINAL_PARENT_ATTRS.append((parent, attr, getattr(parent, attr, _MISSING)))

    ray_stub = _stub("ray")
    ray_stub.get = lambda refs: list(refs) if isinstance(refs, (list, tuple)) else refs
    ray_stub.remote = lambda *args, **kwargs: MagicMock()
    ray_stub.kill = MagicMock()
    ray_stub.util = MagicMock()

    _stub("hydra", main=lambda *a, **kw: (lambda fn: fn))

    def _track(metrics, step=None, **kwargs):
        _TRACKED_CALLS.append((dict(metrics), step))

    class _DummyTimer:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def __call__(self, *args, **kwargs):
            return self

        def inverse_timer(self, *args, **kwargs):
            return self

        def elapsed(self, *args, **kwargs):
            return 0.0

    _stub(
        "coda.utils.tracking",
        track=_track,
        configure_tracking=MagicMock(),
        time_marker=_DummyTimer,
        TimeMarkerAcc=_DummyTimer,
    )

    _stub(
        "coda.agentflow.agent_worker",
        AgentWorker=MagicMock(),
        RouterWorker=MagicMock(),
    )
    _stub("coda.agentflow.agent_flow", AgentFlow=MagicMock())
    _stub(
        "coda.data_factory.data_source",
        RolloutDataSource=MagicMock(),
        RolloutDataSourceWithBuffer=MagicMock(),
    )
    _stub(
        "coda.data_factory.data_processor",
        split_traj_group_by_dp=MagicMock(return_value=[]),
        put_dp_shards_to_ray=MagicMock(return_value=[]),
    )
    _stub(
        "coda.resource_scheduler",
        ResourceScheduler=MagicMock(
            return_value=SimpleNamespace(get_gloo_master_address=lambda: ("127.0.0.1", 29500))
        ),
    )
    _stub(
        "coda.controller.train_manager",
        TrainManager=MagicMock(return_value=MagicMock(async_init=MagicMock(return_value=[]))),
    )
    _stub("coda.controller.rollout_manager", RolloutManager=MagicMock())
    _stub("coda.controller.teacher_manager", TeacherManager=MagicMock())
    _stub(
        "coda.controller.sft_sampler",
        SFTSampler=MagicMock(),
        validate_config=MagicMock(),
    )

    for name in ("coda.controller.rollout_sampler", "coda.controller.trainer", "coda.controller"):
        _forget_module(name)

    from coda.agentflow.trajectory_store import (
        Trajectory as _Trajectory,
        TrajectoryGroup as _TrajectoryGroup,
        TrajectoryStatus as _TrajectoryStatus,
    )
    from coda.controller import rollout_sampler as rs_mod
    from coda.controller import trainer as trainer_mod

    Trajectory = _Trajectory
    TrajectoryGroup = _TrajectoryGroup
    TrajectoryStatus = _TrajectoryStatus
    RolloutSampler = rs_mod.RolloutSampler
    Trainer = trainer_mod.Trainer
    Mode = trainer_mod.Mode


def teardown_module(module):
    for name, original in _ORIGINAL_SYS_MODULES.items():
        if original is _MISSING:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = original
    for parent, attr, original in _ORIGINAL_PARENT_ATTRS:
        if original is _MISSING:
            if hasattr(parent, attr):
                delattr(parent, attr)
        else:
            setattr(parent, attr, original)
    _ORIGINAL_SYS_MODULES.clear()
    _ORIGINAL_PARENT_ATTRS.clear()


def _make_sampler_config():
    return OmegaConf.create(
        {
            "total_steps": 5,
            "fully_async": {
                "enable": True,
                "sliding_window": "no-window",
                "stale_steps": 0,
            },
            "rollout": {
                "partial": False,
                "sampler": {
                    "name": "dynamic",
                    "num_oversample": 0,
                    "max_refill_count": 0,
                    "refill_ratio": 1,
                    "timeout": 10.0,
                },
                "filter": None,
                "eval": {"interval": -1, "temperature": None},
            },
            "data_sources": [
                {
                    "num_prompts_per_step": 1,
                    "num_trajectories_per_prompt": 1,
                    "max_response_len_per_trajectory": 0,
                    "dataset": {},
                    "agent": {},
                }
            ],
        }
    )


def _make_group(prompt_id: str = "epoch0_step0_ds0_prompt0", reward: float = 1.0):
    traj = Trajectory(
        trajectory_id=f"{prompt_id}_t0",
        prompt_id=prompt_id,
        ds_index=0,
        tokens=[1, 2, 3],
        rollout_log_probs=[-0.1],
        rollout_weight_versions=[0],
        reward=reward,
        num_turns=1,
        status=TrajectoryStatus.COMPLETED,
    )
    return TrajectoryGroup(prompt_id=prompt_id, trajectories=[traj])


class TestRolloutSamplerCollectorSync:
    """Verify _collect_groups_loop is synchronized with pause() and _flush_rollout_metrics()."""

    def test_pause_waits_for_collector_before_cleanup(self):
        """pause() must wait for collector to finish _pre_process + mark_ready before _cleanup()."""
        config = _make_sampler_config()
        group = _make_group("epoch0_step0_ds0_prompt0")

        in_preprocess = threading.Event()
        release_preprocess = threading.Event()
        delivered = False
        events: list[str] = []

        class FakeTrajQueue:
            def wait_for_group(self, timeout=0.9, will_collect=None):
                nonlocal delivered
                if not delivered:
                    delivered = True
                    return group
                time.sleep(0.02)
                return None

            def is_empty(self):
                return True

            def pop_all(self):
                return None

        agentflow = SimpleNamespace(
            traj_queue=FakeTrajQueue(),
            generate=MagicMock(),
            abort=AsyncMock(),
        )
        datasource = SimpleNamespace(
            get=MagicMock(return_value=[]),
            buffer=[],
            get_buffer_length=lambda: 0,
        )
        sampler = RolloutSampler(config, [datasource], agentflow)
        sampler.data_filter = SimpleNamespace(apply=lambda g: g)
        sampler._staleness.admit(group.prompt_id)

        orig_pre_process = sampler._pre_process
        orig_cleanup = sampler._cleanup

        def slow_pre_process(g, step):
            in_preprocess.set()
            assert release_preprocess.wait(timeout=5.0)
            result = orig_pre_process(g, step)
            events.append("preprocess_done")
            return result

        async def recording_cleanup(*args, **kwargs):
            events.append(f"cleanup_ready={sampler._staleness.size}")
            return await orig_cleanup(*args, **kwargs)

        sampler._pre_process = slow_pre_process
        sampler._cleanup = recording_cleanup

        loop_thread = threading.Thread(
            target=lambda: asyncio.run(sampler.rollout_loop()), daemon=True
        )
        loop_thread.start()
        try:
            assert in_preprocess.wait(timeout=5.0)

            pause_done = threading.Event()

            def do_pause():
                sampler.pause()
                pause_done.set()

            pause_thread = threading.Thread(target=do_pause, daemon=True)
            pause_thread.start()

            # pause() must block until collector finishes _pre_process + mark_ready.
            time.sleep(0.1)
            assert not pause_done.is_set()
            assert events == []

            release_preprocess.set()
            assert pause_done.wait(timeout=5.0)

            # _cleanup ran only after collector finished _pre_process and mark_ready.
            assert events[0] == "preprocess_done"
            assert events[1] == "cleanup_ready=1"
            assert sampler._collector_idle.is_set()
        finally:
            release_preprocess.set()
            sampler.stop()
            loop_thread.join(timeout=5.0)

    def test_concurrent_stat_metrics_and_flush_never_raises(self):
        """Concurrent _stat_metrics and _flush_rollout_metrics must not raise RuntimeError."""
        config = _make_sampler_config()
        agentflow = SimpleNamespace(traj_queue=MagicMock())
        sampler = RolloutSampler(config, [MagicMock()], agentflow)
        errors: list[BaseException] = []

        def writer():
            try:
                for i in range(200):
                    g = _make_group(f"epoch0_step0_ds0_prompt{i}")
                    sampler._stat_metrics(g, step=0)
                    with sampler._metrics_lock:
                        sampler._dropped_count += 1
            except BaseException as exc:
                errors.append(exc)

        def flusher():
            try:
                for _ in range(200):
                    sampler._flush_rollout_metrics()
            except BaseException as exc:
                errors.append(exc)

        t1 = threading.Thread(target=writer)
        t2 = threading.Thread(target=flusher)
        t1.start()
        t2.start()
        t1.join(timeout=10.0)
        t2.join(timeout=10.0)
        assert errors == []


class TestTrainerFixes:
    """Verify TRAIN_ONLY skips AgentFlow and _fully_async_train_loop stops rollout on error."""

    def _make_trainer_config(self, run_mode: str):
        from coda.controller import trainer as trainer_mod
        from coda.utils.path_utils import resolve_conf_path

        cfg = OmegaConf.load(resolve_conf_path("default.yaml"))
        cfg.run_mode = run_mode
        cfg.colocate = False
        cfg.fully_async.enable = False
        cfg.opd.enable = False
        cfg.critic.enable = False
        cfg.trainer.num_gpus_per_node = 1
        cfg.trainer.num_nodes = 1
        cfg.trainer.save_freq = 0
        cfg.megatron.model.tensor_model_parallel_size = 1
        cfg.megatron.model.pipeline_model_parallel_size = 1
        cfg.megatron.model.context_parallel_size = 1
        cfg.data_sources = [OmegaConf.create({"name": "ds0"})]
        return trainer_mod.normalize_data_sources(cfg)

    def test_train_only_skips_agent_flow(self):
        from coda.controller import trainer as trainer_mod

        agent_flow_cls = MagicMock()
        orig_agent_flow = trainer_mod.AgentFlow
        orig_validate = trainer_mod.validate_multimodal_config
        trainer_mod.AgentFlow = agent_flow_cls
        trainer_mod.validate_multimodal_config = MagicMock()
        try:
            Trainer(self._make_trainer_config("train-only"))
            assert agent_flow_cls.call_count == 0

            Trainer(self._make_trainer_config("sft"))
            assert agent_flow_cls.call_count == 0

            Trainer(self._make_trainer_config("default"))
            assert agent_flow_cls.call_count == 1
        finally:
            trainer_mod.AgentFlow = orig_agent_flow
            trainer_mod.validate_multimodal_config = orig_validate

    def test_fully_async_train_loop_stops_rollout_on_exception(self):
        trainer = Trainer.__new__(Trainer)
        trainer.config = OmegaConf.create({"total_steps": 3})
        trainer.teacher_manager = None
        trainer._process_traj_for_train = MagicMock(return_value=["ref0"])
        trainer.save_ckpt = MagicMock()
        trainer._sync_weights_after_train = MagicMock(return_value=1)
        trainer.train_manager = SimpleNamespace(
            async_train=MagicMock(side_effect=RuntimeError("train boom"))
        )

        stop_event = threading.Event()
        exited_event = threading.Event()

        async def fake_rollout_loop():
            while not stop_event.is_set():
                await asyncio.sleep(0.01)
            exited_event.set()

        async def fake_sampler_call(step):
            return [_make_group("epoch0_step1_ds0_prompt0")]

        sampler = MagicMock()
        sampler.rollout_loop = fake_rollout_loop
        sampler.side_effect = fake_sampler_call
        sampler.stop = MagicMock(side_effect=stop_event.set)
        trainer.rollout_sampler = sampler

        with pytest.raises(RuntimeError, match="train boom"):
            asyncio.run(trainer._fully_async_train_loop(start_step=1, current_weight_version=0))

        sampler.on_step_trained.assert_called_once_with(["epoch0_step1_ds0_prompt0"])
        sampler.stop.assert_called_once()
        assert exited_event.is_set()
