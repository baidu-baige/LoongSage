"""Unit tests for multi-data-source support in fully-asynchronous mode.

Run: python -m pytest tests/ut/controller/test_fully_async_multi_source.py -v
"""
import asyncio
import os
import sys
import threading
import time
from unittest.mock import MagicMock, Mock, patch

import pytest
from omegaconf import OmegaConf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))


_MOCKED_MODULE_KEYS = [
    "ray",
    "mlflow",
    "torch",
    "megatron",
    "megatron.core",
    "coda.resource_scheduler",
    "coda.data_factory.data_source",
    "coda.agentflow.agent_flow",
    "coda.controller.train_manager",
    "coda.controller.rollout_manager",
    "coda.controller.teacher_manager",
    "coda.transfer_mesh",
    "coda.data_factory.data_processor",
    "coda.utils.tracking",
    "coda.utils.checkpoint_utils",
    "coda.controller.rollout_sampler",
    "coda.controller.trainer",
    "coda.controller",
]
_ORIGINAL_SYS_MODULES = {}

RolloutSampler = None
MultiSourceSlidingWindowStrategy = None
Trainer = None
Mode = None
Trajectory = None
TrajectoryGroup = None
TrajectoryStatus = None
TrajQueue = None


def setup_module(module):
    """Install lightweight mocks for heavy/unavailable deps (ray, torch, megatron, mlflow)."""
    global RolloutSampler, MultiSourceSlidingWindowStrategy, Trainer, Mode
    global Trajectory, TrajectoryGroup, TrajectoryStatus, TrajQueue

    for key in _MOCKED_MODULE_KEYS:
        if key in sys.modules:
            _ORIGINAL_SYS_MODULES[key] = sys.modules[key]

    sys.modules["ray"] = MagicMock()
    sys.modules["ray"].is_initialized = lambda: True
    sys.modules["ray"].get = lambda x: x
    sys.modules["mlflow"] = MagicMock()
    sys.modules["torch"] = MagicMock()
    sys.modules["megatron"] = MagicMock()
    sys.modules["megatron.core"] = MagicMock()
    sys.modules["coda.resource_scheduler"] = MagicMock()
    sys.modules["coda.data_factory.data_source"] = MagicMock()
    sys.modules["coda.agentflow.agent_flow"] = MagicMock()
    sys.modules["coda.controller.train_manager"] = MagicMock()
    sys.modules["coda.controller.rollout_manager"] = MagicMock()
    sys.modules["coda.controller.teacher_manager"] = MagicMock()
    sys.modules["coda.transfer_mesh"] = MagicMock()
    sys.modules["coda.data_factory.data_processor"] = MagicMock()

    mock_tracking = MagicMock()
    mock_tracking.configure_tracking = lambda x: "test_run_id"
    sys.modules["coda.utils.tracking"] = mock_tracking

    mock_ckpt_utils = MagicMock()
    mock_ckpt_utils.should_save = lambda cfg, step: True
    sys.modules["coda.utils.checkpoint_utils"] = mock_ckpt_utils

    # Ensure fresh imports of the modules under test with the mocks in place.
    for mod in ("coda.controller", "coda.controller.rollout_sampler", "coda.controller.trainer"):
        sys.modules.pop(mod, None)

    from coda.agentflow.trajectory_queue import TrajQueue as _TQ
    from coda.agentflow.trajectory_store import (
        Trajectory as _Traj,
        TrajectoryGroup as _TG,
        TrajectoryStatus as _TS,
    )
    from coda.controller.rollout_sampler import (
        MultiSourceSlidingWindowStrategy as _MSSWS,
        RolloutSampler as _RS,
    )
    from coda.controller.trainer import Mode as _Mode, Trainer as _Trainer

    TrajQueue = _TQ
    Trajectory = _Traj
    TrajectoryGroup = _TG
    TrajectoryStatus = _TS
    RolloutSampler = _RS
    MultiSourceSlidingWindowStrategy = _MSSWS
    Trainer = _Trainer
    Mode = _Mode


def teardown_module(module):
    """Restore sys.modules so mocks never leak to other test modules."""
    for key in _MOCKED_MODULE_KEYS:
        if key in _ORIGINAL_SYS_MODULES:
            sys.modules[key] = _ORIGINAL_SYS_MODULES[key]
        else:
            sys.modules.pop(key, None)


def _make_config(
    ds_prompts=(2, 3),
    ds_trajs=(2, 2),
    sliding_window="no-window",
    stale_steps=0.0,
    mini_batch_size=10,
    dp_size=1,
    colocate=False,
    num_oversample=0,
    partial=True,
):
    data_sources = [
        {
            "dataset": {"eval_prompt_data_path": None},
            "agent": {"name": None},
            "num_prompts_per_step": p,
            "num_trajectories_per_prompt": n,
            "max_response_len_per_trajectory": 1024,
        }
        for p, n in zip(ds_prompts, ds_trajs)
    ]
    return OmegaConf.create(
        {
            "run_mode": "default",
            "colocate": colocate,
            "total_steps": 10,
            "fully_async": {
                "enable": True,
                "sliding_window": sliding_window,
                "stale_steps": stale_steps,
            },
            "rollout": {
                "partial": partial,
                "mask_offpolicy_in_partial_rollout": False,
                "sampler": {
                    "name": "dynamic",
                    "num_oversample": num_oversample,
                    "max_refill_count": 10,
                    "refill_ratio": 2,
                    "timeout": 60.0,
                },
                "filter": None,
                "eval": {"interval": -1, "temperature": None},
            },
            "data_sources": data_sources,
            "trainer": {
                "mini_batch_size": mini_batch_size,
                "forward_only": False,
                "save_freq": 1,
                "save_checkpoint": True,
                "save_hf": False,
            },
            "algorithm": {"ref_kl": {"enable": False}},
            "opd": {"enable": False, "teachers": []},
            "critic": {"enable": False},
        }
    )


def _make_group(prompt_id: str, ds_index: int, num_trajs: int = 2, status=None) -> object:
    status = status or TrajectoryStatus.COMPLETED
    trajs = [
        Trajectory(
            trajectory_id=f"{prompt_id}_traj{i}",
            prompt_id=prompt_id,
            prompt="hello",
            tokens=[1, 2, 3, 4],
            loss_masks=[0, 1, 1, 0],
            rollout_log_probs=[0.0, -0.1, -0.2, 0.0],
            rollout_weight_versions=[-1, 0, 0, -1],
            reward=1.0,
            status=status,
            ds_index=ds_index,
        )
        for i in range(num_trajs)
    ]
    return TrajectoryGroup(prompt_id=prompt_id, trajectories=trajs)


# ---------------------------------------------------------------------------
# 1. PipelineBuffer partitioning & __call__ proportions
# ---------------------------------------------------------------------------


class TestMultiSourcePipelineBuffer:
    """Tests for per-data-source PipelineBuffer partitioning and draining."""

    def test_init_creates_per_ds_pipeline_bufs(self):
        cfg = _make_config(ds_prompts=(2, 3))
        sampler = RolloutSampler(cfg, [Mock(), Mock()], Mock())

        assert set(sampler.pipeline_bufs.keys()) == {0, 1}
        assert sampler._groups_per_step_by_ds == {0: 2, 1: 3}
        assert sampler._groups_per_step == 5
        assert sampler.pipeline_buf is sampler.pipeline_bufs[0]

    def test_same_epoch_prompt_idx_across_sources_do_not_collide(self):
        """Identical (epoch, prompt) numbers from different ds_index go to separate buffers."""
        cfg = _make_config(ds_prompts=(1, 1))
        sampler = RolloutSampler(cfg, [Mock(), Mock()], Mock())

        g0 = _make_group("epoch0_step0_ds0_prompt0", ds_index=0)
        g1 = _make_group("epoch0_step0_ds1_prompt0", ds_index=1)

        assert sampler.pipeline_bufs[0].put(g0) is True
        assert sampler.pipeline_bufs[1].put(g1) is True
        assert sampler.pipeline_bufs[0].qsize == 1
        assert sampler.pipeline_bufs[1].qsize == 1

    def test_call_preserves_exact_per_source_proportions(self):
        """__call__ drains ds_cfg.num_prompts_per_step from each ds buffer."""
        cfg = _make_config(ds_prompts=(2, 3))
        sampler = RolloutSampler(cfg, [Mock(), Mock()], Mock())

        # Push extra items into ds0 (fast source) and exact quota into ds1 (slow source).
        for i in range(5):
            sampler.pipeline_bufs[0].put(_make_group(f"epoch0_step0_ds0_prompt{i}", ds_index=0))
        for i in range(3):
            sampler.pipeline_bufs[1].put(_make_group(f"epoch0_step0_ds1_prompt{i}", ds_index=1))

        batch = asyncio.run(sampler(step=1))

        assert len(batch) == 5
        ds0_groups = [g for g in batch if g.trajectories[0].ds_index == 0]
        ds1_groups = [g for g in batch if g.trajectories[0].ds_index == 1]
        assert len(ds0_groups) == 2
        assert len(ds1_groups) == 3
        # Remaining 3 groups stay in ds0 buffer without starving ds1.
        assert sampler.pipeline_bufs[0].qsize == 3
        assert sampler.pipeline_bufs[1].qsize == 0

    def test_snapshot_pipeline_buf_returns_all_sources(self):
        cfg = _make_config(ds_prompts=(2, 3))
        sampler = RolloutSampler(cfg, [Mock(), Mock()], Mock())

        g0 = _make_group("epoch0_step0_ds0_prompt0", ds_index=0)
        g1 = _make_group("epoch0_step0_ds1_prompt0", ds_index=1)
        sampler.pipeline_bufs[0].put(g0)
        sampler.pipeline_bufs[1].put(g1)

        snap = sampler.snapshot_pipeline_buf()
        assert len(snap) == 2
        assert {g.trajectories[0].ds_index for g in snap} == {0, 1}


# ---------------------------------------------------------------------------
# 2. Per-source SlidingWindowStrategy
# ---------------------------------------------------------------------------


class TestMultiSourceSlidingWindowStrategy:
    """Tests for MultiSourceSlidingWindowStrategy routing and isolation."""

    @pytest.mark.parametrize("strategy_name", ["no-window", "window-gated", "windowed-fifo"])
    def test_independent_capacity_per_source(self, strategy_name):
        cfg = _make_config(ds_prompts=(2, 4), sliding_window=strategy_name, stale_steps=0.0)
        strategy = MultiSourceSlidingWindowStrategy(cfg)

        assert strategy.compute_dispatch_count(0, buf_qsize=0) == 2
        assert strategy.compute_dispatch_count(1, buf_qsize=0) == 4

        # Saturate ds0; ds1 must remain unaffected.
        strategy.on_dispatched(0, [_make_group("p0_0", 0), _make_group("p0_1", 0)])
        assert strategy.compute_dispatch_count(0, buf_qsize=0) == 0
        assert strategy.compute_dispatch_count(1, buf_qsize=0) == 4

        # Collect one from ds0 -> ds0 opens up, ds1 unchanged.
        strategy.on_collected(0, "p0_0")
        assert strategy.compute_dispatch_count(0, buf_qsize=0) == 1
        assert strategy.compute_dispatch_count(1, buf_qsize=0) == 4

        # Reset clears both.
        strategy.on_reset()
        assert strategy.compute_dispatch_count(0, buf_qsize=0) == 2
        assert strategy.compute_dispatch_count(1, buf_qsize=0) == 4

    def test_will_collect_routes_by_ds_index_in_windowed_fifo(self):
        cfg = _make_config(ds_prompts=(1, 2), sliding_window="windowed-fifo", stale_steps=1.0)
        strategy = MultiSourceSlidingWindowStrategy(cfg)

        # ds0 window=1, dispatch 2 groups -> seq 0 ok, seq 1 outside window
        g0_0 = _make_group("p0_0", ds_index=0)
        g0_1 = _make_group("p0_1", ds_index=0)
        strategy.on_dispatched(0, [g0_0, g0_1])

        # ds1 window=2, dispatch 2 groups -> both seq 0 and seq 1 inside window
        g1_0 = _make_group("p1_0", ds_index=1)
        g1_1 = _make_group("p1_1", ds_index=1)
        strategy.on_dispatched(1, [g1_0, g1_1])

        assert strategy.will_collect({t.trajectory_id: t for t in g0_0.trajectories}) is True
        assert strategy.will_collect({t.trajectory_id: t for t in g0_1.trajectories}) is False
        assert strategy.will_collect({t.trajectory_id: t for t in g1_0.trajectories}) is True
        assert strategy.will_collect({t.trajectory_id: t for t in g1_1.trajectories}) is True


# ---------------------------------------------------------------------------
# 3. rollout_loop & _collect_groups_loop & pause() synchronization
# ---------------------------------------------------------------------------


class TestMultiSourceRolloutLoop:
    """End-to-end async rollout_loop + _collect_groups_loop + pause() tests."""

    def test_rollout_loop_dispatches_all_sources_and_pauses_cleanly(self):
        cfg = _make_config(ds_prompts=(1, 2), ds_trajs=(2, 2), mini_batch_size=6, partial=True)
        traj_queue = TrajQueue(group_sizes={0: 2, 1: 2})

        counters = {0: 0, 1: 0}

        def make_ds(ds_idx):
            ds = Mock()
            ds.ds_index = ds_idx
            ds.add = Mock()

            def _get(num, step):
                groups = []
                for _ in range(num):
                    idx = counters[ds_idx]
                    counters[ds_idx] += 1
                    groups.append(_make_group(f"epoch0_step{step}_ds{ds_idx}_prompt{idx}", ds_index=ds_idx))
                return groups

            ds.get = Mock(side_effect=_get)
            return ds

        async def _generate(trajs):
            for t in trajs:
                traj_queue.add(t)

        async def _abort():
            return None

        agentflow = Mock()
        agentflow.traj_queue = traj_queue
        agentflow.generate = _generate
        agentflow.abort = _abort

        import threading

        sampler = RolloutSampler(cfg, [make_ds(0), make_ds(1)], agentflow)
        loop_thread = threading.Thread(
            target=lambda: asyncio.run(sampler.rollout_loop()),
            daemon=True,
        )
        loop_thread.start()

        async def _run():
            batch = await sampler(step=0)
            assert len(batch) == 3
            assert sum(1 for g in batch if g.trajectories[0].ds_index == 0) == 1
            assert sum(1 for g in batch if g.trajectories[0].ds_index == 1) == 2

            sampler.pause()
            assert sampler.is_paused() is True
            assert sampler._collector_paused.is_set() is True

            sampler.resume()
            assert sampler.step == 1
            sampler.stop()

        try:
            asyncio.run(_run())
        finally:
            sampler.stop()
            loop_thread.join(timeout=5.0)
            assert not loop_thread.is_alive()


# ---------------------------------------------------------------------------
# 4. Trainer._validate_config() and Trainer.save_ckpt()
# ---------------------------------------------------------------------------


class TestTrainerMultiSourceFullyAsync:
    """Tests for Trainer._validate_config and save_ckpt with multiple data sources."""

    def _make_bare_trainer(self, cfg, dp_size=1):
        trainer = Trainer.__new__(Trainer)
        trainer.config = cfg
        trainer.dp_size = dp_size
        trainer.is_fully_async = cfg.fully_async.enable
        trainer.is_colocated = cfg.colocate
        return trainer

    def test_validate_config_allows_multiple_data_sources(self):
        cfg = _make_config(ds_prompts=(2, 4), ds_trajs=(2, 2), mini_batch_size=6)
        trainer = self._make_bare_trainer(cfg, dp_size=1)
        # total_trajs = 2*2 + 4*2 = 12; num_mini_batch = 12 // 6 = 2; 2 % 2 == 0 and 4 % 2 == 0.
        trainer._validate_config()

    def test_validate_config_still_checks_colocate_and_oversample(self):
        cfg_colocate = _make_config(ds_prompts=(2, 2), mini_batch_size=8, colocate=True)
        with pytest.raises(ValueError, match="colocate"):
            self._make_bare_trainer(cfg_colocate)._validate_config()

        cfg_oversample = _make_config(ds_prompts=(2, 2), mini_batch_size=8, num_oversample=1)
        with pytest.raises(ValueError, match="num_oversample"):
            self._make_bare_trainer(cfg_oversample)._validate_config()

    def test_save_ckpt_partitions_pipeline_groups_by_ds_index(self):
        cfg = _make_config(ds_prompts=(2, 3))
        trainer = self._make_bare_trainer(cfg)

        g0_a = _make_group("epoch0_step0_ds0_prompt0", ds_index=0)
        g0_b = _make_group("epoch0_step0_ds0_prompt1", ds_index=0)
        g1_a = _make_group("epoch0_step0_ds1_prompt0", ds_index=1)

        trainer.rollout_sampler = Mock()
        trainer.rollout_sampler.snapshot_pipeline_buf = Mock(return_value=[g0_a, g1_a, g0_b])
        trainer.train_manager = Mock()
        trainer.train_manager.async_save_model = Mock(return_value=None)

        ds0 = Mock()
        ds0.ds_index = 0
        ds1 = Mock()
        ds1.ds_index = 1
        ds2 = Mock()
        ds2.ds_index = 2
        trainer.datasources = [ds0, ds1, ds2]

        trainer.save_ckpt(step=1)

        ds0.save.assert_called_once_with(1, additional_groups=[g0_a, g0_b])
        ds1.save.assert_called_once_with(1, additional_groups=[g1_a])
        ds2.save.assert_called_once_with(1, additional_groups=None)
