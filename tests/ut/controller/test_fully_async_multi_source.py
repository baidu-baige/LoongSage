"""Unit tests for multi-data-source and multi-agent support in fully-async mode.

Run: python -m pytest tests/ut/controller/test_fully_async_multi_source.py -v
"""
import asyncio
import os
import sys
import threading
import time
from unittest.mock import AsyncMock, MagicMock, Mock, patch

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
_MISSING = object()
_ORIGINAL_SYS_MODULES = {}
_ORIGINAL_PARENT_ATTRS = []

RolloutSampler = None
StalenessGuard = None
StalenessInfeasible = None
WindowPolicy = None
_DSConfigView = None
create_strategy = None
Trainer = None
Trajectory = None
TrajectoryGroup = None
TrajectoryStatus = None
TrajQueue = None


def setup_module(module):
    """Install lightweight mocks for heavy/unavailable deps (ray, torch, megatron, mlflow)."""
    global RolloutSampler, StalenessGuard, StalenessInfeasible, WindowPolicy
    global _DSConfigView, create_strategy, Trainer
    global Trajectory, TrajectoryGroup, TrajectoryStatus, TrajQueue

    _ORIGINAL_SYS_MODULES.clear()
    _ORIGINAL_PARENT_ATTRS.clear()
    for key in _MOCKED_MODULE_KEYS:
        _ORIGINAL_SYS_MODULES[key] = sys.modules.get(key, _MISSING)
        parent_name, _, attr = key.rpartition(".")
        if parent_name:
            parent = sys.modules.get(parent_name)
            if parent is not None:
                _ORIGINAL_PARENT_ATTRS.append((parent, attr, getattr(parent, attr, _MISSING)))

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

    try:
        from coda.agentflow.trajectory_queue import TrajQueue as _TQ
        from coda.agentflow.trajectory_store import (
            Trajectory as _Traj,
            TrajectoryGroup as _TG,
            TrajectoryStatus as _TS,
        )
        from coda.controller.rollout_sampler import (
            RolloutSampler as _RS,
            StalenessGuard as _SG,
            StalenessInfeasible as _SI,
            WindowPolicy as _WP,
            _DSConfigView as _DCV,
            create_strategy as _CS,
        )
        from coda.controller.trainer import Trainer as _Trainer
    except BaseException:
        teardown_module(module)
        raise

    TrajQueue = _TQ
    Trajectory = _Traj
    TrajectoryGroup = _TG
    TrajectoryStatus = _TS
    RolloutSampler = _RS
    StalenessGuard = _SG
    StalenessInfeasible = _SI
    WindowPolicy = _WP
    _DSConfigView = _DCV
    create_strategy = _CS
    Trainer = _Trainer


def teardown_module(module):
    """Restore sys.modules and parent package attributes so mocks never leak to other test modules."""
    for key, original in _ORIGINAL_SYS_MODULES.items():
        if original is _MISSING:
            sys.modules.pop(key, None)
        else:
            sys.modules[key] = original
    for parent, attr, original in _ORIGINAL_PARENT_ATTRS:
        if original is _MISSING:
            if hasattr(parent, attr):
                delattr(parent, attr)
        else:
            setattr(parent, attr, original)
    _ORIGINAL_SYS_MODULES.clear()
    _ORIGINAL_PARENT_ATTRS.clear()


def _make_config(
    ds_prompts=(2, 3),
    ds_trajs=(2, 2),
    ds_agents=None,
    sliding_window="no-window",
    stale_steps=0,
    mini_batch_size=10,
    colocate=False,
    num_oversample=0,
    run_mode="default",
    partial=True,
    timeout=5.0,
):
    if ds_agents is None:
        ds_agents = [None] * len(ds_prompts)
    data_sources = [
        {
            "dataset": {"eval_prompt_data_path": None},
            "agent": {"name": agent_name},
            "num_prompts_per_step": p,
            "num_trajectories_per_prompt": n,
            "max_response_len_per_trajectory": 1024,
        }
        for p, n, agent_name in zip(ds_prompts, ds_trajs, ds_agents)
    ]
    return OmegaConf.create(
        {
            "run_mode": run_mode,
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
                    "timeout": timeout,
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


def _make_group(
    prompt_id: str,
    ds_index: int,
    num_trajs: int = 2,
    status=None,
    start_version: int = 0,
    end_version: int = 0,
    agent_tag: str | None = None,
    is_eval: bool = False,
):
    status = status or TrajectoryStatus.COMPLETED
    trajs = [
        Trajectory(
            trajectory_id=f"{prompt_id}_traj{i}",
            prompt_id=prompt_id,
            prompt="hello",
            tokens=[1, 2, 3, 4],
            loss_masks=[0, 1, 1, 0],
            rollout_log_probs=[0.0, -0.1, -0.2, 0.0],
            rollout_weight_versions=[-1, start_version, end_version, -1],
            start_rollout_weight_version=start_version,
            end_rollout_weight_version=end_version,
            reward=1.0,
            status=status,
            ds_index=ds_index,
            is_eval=is_eval,
            metadata={"agent": agent_tag} if agent_tag else {},
        )
        for i in range(num_trajs)
    ]
    return TrajectoryGroup(prompt_id=prompt_id, trajectories=trajs)


# ---------------------------------------------------------------------------
# 1. Per-source StalenessGuard partitioning & backwards compatibility
# ---------------------------------------------------------------------------


class TestMultiSourceStalenessGuards:
    """Tests for per-data-source StalenessGuard creation and backwards compatibility."""

    def test_init_creates_per_ds_guards_without_pipeline_buf(self):
        cfg = _make_config(ds_prompts=(2, 3), stale_steps=2)
        sampler = RolloutSampler(cfg, [Mock(), Mock()], Mock())

        assert not hasattr(sampler, "pipeline_buf")
        assert sampler._staleness is None
        assert set(sampler._staleness_guards.keys()) == {0, 1}
        assert sampler._groups_per_step_by_ds == {0: 2, 1: 3}
        assert sampler._groups_per_step == 5

        assert sampler._staleness_guards[0].batch_size == 2
        assert sampler._staleness_guards[0].stale_steps == 2
        assert sampler._staleness_guards[0].capacity == 6

        assert sampler._staleness_guards[1].batch_size == 3
        assert sampler._staleness_guards[1].stale_steps == 2
        assert sampler._staleness_guards[1].capacity == 9

    def test_single_ds_backwards_compatibility(self):
        cfg = _make_config(ds_prompts=(4,), ds_trajs=(2,), stale_steps=1.0, mini_batch_size=4)
        sampler = RolloutSampler(cfg, [Mock()], Mock())

        assert not hasattr(sampler, "pipeline_buf")
        assert sampler._staleness is sampler._staleness_guards[0]
        assert sampler._staleness.stale_steps == 1
        assert sampler._staleness.capacity == 8
        assert sampler._groups_per_step == 4

        policy = create_strategy(cfg)
        sampler._policy = policy
        assert sampler._policy is policy
        assert sampler._policies[0] is policy

        # Direct single-DS guard usage still works seamlessly with __call__ and on_step_trained.
        sampler._staleness.start_step(0)
        pids = [f"epoch0_step0_ds0_prompt{i}" for i in range(4)]
        for pid in pids:
            sampler._staleness.admit(pid)
            sampler._staleness.mark_ready(pid, _make_group(pid, ds_index=0))

        batch = asyncio.run(sampler(step=0))
        assert [g.prompt_id for g in batch] == pids
        sampler.on_step_trained(pids)
        assert sampler._staleness.view().untrained == 0
        assert sampler._staleness.view().pulled == 0

    def test_same_epoch_prompt_idx_across_sources_do_not_collide(self):
        cfg = _make_config(ds_prompts=(1, 1), stale_steps=1)
        sampler = RolloutSampler(cfg, [Mock(), Mock()], Mock())

        g0 = _make_group("epoch0_step0_ds0_prompt0", ds_index=0)
        g1 = _make_group("epoch0_step0_ds1_prompt0", ds_index=1)
        for ds_idx, g in ((0, g0), (1, g1)):
            guard = sampler._staleness_guards[ds_idx]
            guard.start_step(0)
            guard.admit(g.prompt_id)
            guard.mark_ready(g.prompt_id, g)

        assert sampler._staleness_guards[0].size == 1
        assert sampler._staleness_guards[1].size == 1

    def test_call_preserves_exact_per_source_proportions(self):
        cfg = _make_config(ds_prompts=(2, 3), stale_steps=2)
        sampler = RolloutSampler(cfg, [Mock(), Mock()], Mock())
        for guard in sampler._staleness_guards.values():
            guard.start_step(0)

        # ds0 (fast) has 5 ready groups; ds1 (slow) has exactly its quota of 3.
        for i in range(5):
            pid = f"epoch0_step0_ds0_prompt{i}"
            sampler._staleness_guards[0].admit(pid)
            sampler._staleness_guards[0].mark_ready(pid, _make_group(pid, ds_index=0))
        for i in range(3):
            pid = f"epoch0_step0_ds1_prompt{i}"
            sampler._staleness_guards[1].admit(pid)
            sampler._staleness_guards[1].mark_ready(pid, _make_group(pid, ds_index=1))

        batch = asyncio.run(sampler(step=0))

        assert len(batch) == 5
        assert sum(1 for g in batch if g.trajectories[0].ds_index == 0) == 2
        assert sum(1 for g in batch if g.trajectories[0].ds_index == 1) == 3
        # Surplus stays ready in ds0 without starving ds1.
        assert sampler._staleness_guards[0].size == 3
        assert sampler._staleness_guards[1].size == 0

    def test_call_skips_zero_quota_source(self):
        cfg = _make_config(ds_prompts=(0, 2), ds_trajs=(2, 2), mini_batch_size=4)
        sampler = RolloutSampler(cfg, [Mock(), Mock()], Mock())
        for guard in sampler._staleness_guards.values():
            guard.start_step(0)
        for i in range(2):
            pid = f"epoch0_step0_ds1_prompt{i}"
            sampler._staleness_guards[1].admit(pid)
            sampler._staleness_guards[1].mark_ready(pid, _make_group(pid, ds_index=1))

        batch = asyncio.run(sampler(step=0))
        assert len(batch) == 2
        assert all(g.trajectories[0].ds_index == 1 for g in batch)

    def test_call_timeout_names_stalled_source(self):
        cfg = _make_config(ds_prompts=(1, 1), stale_steps=1, timeout=0.15)
        sampler = RolloutSampler(cfg, [Mock(), Mock()], Mock())
        for guard in sampler._staleness_guards.values():
            guard.start_step(0)
        pid0 = "epoch0_step0_ds0_prompt0"
        sampler._staleness_guards[0].admit(pid0)
        sampler._staleness_guards[0].mark_ready(pid0, _make_group(pid0, ds_index=0))

        with pytest.raises(TimeoutError, match="ds1"):
            asyncio.run(sampler(step=0))

    def test_call_cancels_sibling_waiter_on_staleness_infeasible(self):
        cfg = _make_config(ds_prompts=(1, 1), stale_steps=0, timeout=10.0)
        sampler = RolloutSampler(cfg, [Mock(), Mock()], Mock())
        g0, g1 = sampler._staleness_guards[0], sampler._staleness_guards[1]
        g0.start_step(0)
        g1.start_step(0)

        # ds0 violates train_by at step 1; ds1 has nothing ready (would block for 10s).
        pid0 = "epoch0_step0_ds0_prompt0"
        g0.admit(pid0)
        g0.note_first_version(pid0, 0)
        g0.start_step(1)
        g1.start_step(1)

        t0 = time.monotonic()
        with pytest.raises(StalenessInfeasible, match="train_by"):
            asyncio.run(sampler(step=1))
        elapsed = time.monotonic() - t0
        assert elapsed < 2.0

    def test_snapshot_and_on_step_trained_and_resume_route_per_source(self):
        cfg = _make_config(ds_prompts=(1, 2), stale_steps=1)
        sampler = RolloutSampler(cfg, [Mock(), Mock()], Mock())
        for guard in sampler._staleness_guards.values():
            guard.start_step(0)

        g0 = _make_group("epoch0_step0_ds0_prompt0", ds_index=0)
        g1a = _make_group("epoch0_step0_ds1_prompt0", ds_index=1)
        g1b = _make_group("epoch0_step0_ds1_prompt1", ds_index=1)
        sampler._staleness_guards[0].admit(g0.prompt_id)
        sampler._staleness_guards[0].mark_ready(g0.prompt_id, g0)
        for g in (g1a, g1b):
            sampler._staleness_guards[1].admit(g.prompt_id)
            sampler._staleness_guards[1].mark_ready(g.prompt_id, g)

        snap = sampler.snapshot_trainable_groups()
        assert {g.prompt_id for g in snap} == {g0.prompt_id, g1a.prompt_id, g1b.prompt_id}
        # Non-destructive.
        assert sampler._staleness_guards[0].size == 1
        assert sampler._staleness_guards[1].size == 2

        batch = asyncio.run(sampler(step=0))
        sampler.on_step_trained([g.prompt_id for g in batch])
        assert sampler._staleness_guards[0].view().untrained == 0
        assert sampler._staleness_guards[1].view().untrained == 0

        with pytest.raises(KeyError):
            sampler.on_step_trained(["nonexistent_prompt"])

        # resume advances every guard's version and remaining slots.
        sampler.resume()
        assert sampler.step == 1
        assert sampler._staleness_guards[0].view().remaining == 1
        assert sampler._staleness_guards[1].view().remaining == 2
        assert sampler._staleness_guards[0]._now_version == 1
        assert sampler._staleness_guards[1]._now_version == 1

    def test_stop_wakes_blocked_multi_ds_call_immediately(self):
        cfg = _make_config(ds_prompts=(1, 1), stale_steps=1, timeout=10.0)
        sampler = RolloutSampler(cfg, [Mock(), Mock()], Mock())
        for guard in sampler._staleness_guards.values():
            guard.start_step(0)

        stopper = threading.Timer(0.1, sampler.stop)
        stopper.start()
        t0 = time.monotonic()
        try:
            result = asyncio.run(sampler(step=0))
        finally:
            stopper.cancel()

        assert result == []
        assert time.monotonic() - t0 < 2.0


# ---------------------------------------------------------------------------
# 2. Per-source window policies & _will_collect isolation
# ---------------------------------------------------------------------------


class TestMultiSourceWindowPolicies:
    """Tests for _DSConfigView policy scoping and _will_collect routing."""

    @pytest.mark.parametrize("strategy_name", ["no-window", "window-gated", "windowed-fifo"])
    def test_independent_dispatch_budget_and_capacity_per_source(self, strategy_name):
        cfg = _make_config(ds_prompts=(2, 4), sliding_window=strategy_name, stale_steps=1)
        sampler = RolloutSampler(cfg, [Mock(), Mock()], Mock())
        sampler._policies = {
            ds_idx: create_strategy(_DSConfigView(cfg, ds_idx))
            for ds_idx in sampler._staleness_guards
        }
        g0, g1 = sampler._staleness_guards[0], sampler._staleness_guards[1]
        p0, p1 = sampler._policies[0], sampler._policies[1]
        g0.start_step(0)
        g1.start_step(0)

        assert g0.dispatch_budget(p0) == 4
        assert g1.dispatch_budget(p1) == 8

        # Saturate ds0; ds1 must remain completely unaffected.
        for i in range(4):
            g0.admit(f"epoch0_step0_ds0_prompt{i}")
        assert g0.dispatch_budget(p0) == 0
        assert g1.dispatch_budget(p1) == 8

        # Drop one from ds0 -> only ds0 opens up.
        g0.drop("epoch0_step0_ds0_prompt0")
        assert g0.dispatch_budget(p0) == 1
        assert g1.dispatch_budget(p1) == 8

    def test_will_collect_routes_by_ds_index_in_windowed_fifo(self):
        cfg = _make_config(ds_prompts=(1, 2), sliding_window="windowed-fifo", stale_steps=1)
        sampler = RolloutSampler(cfg, [Mock(), Mock()], Mock())
        sampler._policies = {
            ds_idx: create_strategy(_DSConfigView(cfg, ds_idx))
            for ds_idx in sampler._staleness_guards
        }

        # ds0 window=1: seq 0 ok, seq 1 held.
        g0_0 = _make_group("epoch0_step0_ds0_prompt0", ds_index=0)
        g0_1 = _make_group("epoch0_step0_ds0_prompt1", ds_index=0)
        sampler._staleness_guards[0].admit(g0_0.prompt_id)
        sampler._staleness_guards[0].admit(g0_1.prompt_id)

        # ds1 window=2: both seq 0 and seq 1 ok.
        g1_0 = _make_group("epoch0_step0_ds1_prompt0", ds_index=1)
        g1_1 = _make_group("epoch0_step0_ds1_prompt1", ds_index=1)
        sampler._staleness_guards[1].admit(g1_0.prompt_id)
        sampler._staleness_guards[1].admit(g1_1.prompt_id)

        assert sampler._will_collect({t.trajectory_id: t for t in g0_0.trajectories}) is True
        assert sampler._will_collect({t.trajectory_id: t for t in g0_1.trajectories}) is False
        assert sampler._will_collect({t.trajectory_id: t for t in g1_0.trajectories}) is True
        assert sampler._will_collect({t.trajectory_id: t for t in g1_1.trajectories}) is True

        # Aborted and eval groups are always held regardless of ds_index.
        aborted = _make_group("epoch0_step0_ds1_prompt0", ds_index=1, status=TrajectoryStatus.ABORTED)
        eval_g = _make_group("epoch0_step0_ds1_prompt0", ds_index=1, is_eval=True)
        assert sampler._will_collect({t.trajectory_id: t for t in aborted.trajectories}) is False
        assert sampler._will_collect({t.trajectory_id: t for t in eval_g.trajectories}) is False


# ---------------------------------------------------------------------------
# 3. Cleanup, restore, and checkpoint buffer admission per source
# ---------------------------------------------------------------------------


class TestMultiSourceCleanupAndRestore:
    """Tests for _cleanup and _admit_restored_groups across multiple sources."""

    @pytest.mark.asyncio
    async def test_cleanup_restores_and_drops_per_source_independently(self):
        cfg = _make_config(ds_prompts=(2, 2), ds_trajs=(2, 3), stale_steps=1, partial=True)
        ds0, ds1 = Mock(), Mock()
        agentflow = Mock()
        agentflow.abort = AsyncMock()
        agentflow.traj_queue = Mock()
        sampler = RolloutSampler(cfg, [ds0, ds1], agentflow)
        g0, g1 = sampler._staleness_guards[0], sampler._staleness_guards[1]
        g0.start_step(0)
        g1.start_step(0)

        p0_keep = "epoch0_step0_ds0_prompt0"
        p0_drop = "epoch0_step0_ds0_prompt1"
        p1_keep = "epoch0_step0_ds1_prompt0"
        p1_ready = "epoch0_step0_ds1_prompt1"
        g0.admit(p0_keep)
        g0.admit(p0_drop)
        g1.admit(p1_keep)
        g1.admit(p1_ready)
        g1.mark_ready(p1_ready, _make_group(p1_ready, ds_index=1, num_trajs=3))

        drained = (
            _make_group(p0_keep, ds_index=0, num_trajs=2, status=TrajectoryStatus.ABORTED, start_version=0).trajectories
            + _make_group(p0_drop, ds_index=0, num_trajs=1, status=TrajectoryStatus.ABORTED, start_version=0).trajectories
            + _make_group(p1_keep, ds_index=1, num_trajs=3, status=TrajectoryStatus.ABORTED, start_version=-1).trajectories
        )
        sampler.traj_queue.is_empty = Mock(side_effect=[False, True])
        sampler.traj_queue.pop_all = Mock(return_value=drained)

        with patch("coda.controller.rollout_sampler.track"):
            await sampler._cleanup(set(), step=0)

        g0.start_step(1)
        g1.start_step(1)

        # ds0: complete group restored (first_version=0 -> train_by=1), incomplete dropped.
        ds0.add.assert_called_once()
        assert [g.prompt_id for g in ds0.add.call_args.args[0]] == [p0_keep]
        assert g0.train_by_of(p0_keep) == 1
        assert g0.train_by_of(p0_drop) is None

        # ds1: complete group restored (no first token -> train_by moved to 2), ready group preserved.
        ds1.add.assert_called_once()
        assert [g.prompt_id for g in ds1.add.call_args.args[0]] == [p1_keep]
        assert g1.train_by_of(p1_keep) == 2
        assert g1.size == 1

    def test_admit_restored_groups_counts_each_source_against_its_own_budget(self):
        cfg = _make_config(ds_prompts=(2, 3), stale_steps=1)
        ds0, ds1 = Mock(), Mock()
        ds0.buffer = [_make_group("epoch0_step2_ds0_prompt0", ds_index=0)]
        ds1.buffer = [
            _make_group("epoch0_step2_ds1_prompt0", ds_index=1),
            _make_group("epoch0_step2_ds1_prompt1", ds_index=1),
        ]
        sampler = RolloutSampler(cfg, [ds0, ds1], Mock())
        sampler._policies = {
            ds_idx: create_strategy(_DSConfigView(cfg, ds_idx))
            for ds_idx in sampler._staleness_guards
        }
        for guard in sampler._staleness_guards.values():
            guard.start_step(3)

        sampler._admit_restored_groups()

        assert sampler._staleness_guards[0].view().untrained == 1
        assert sampler._staleness_guards[1].view().untrained == 2
        assert sampler._staleness_guards[0].dispatch_budget(sampler._policies[0]) == 3  # 4 - 1
        assert sampler._staleness_guards[1].dispatch_budget(sampler._policies[1]) == 4  # 6 - 2


# ---------------------------------------------------------------------------
# 4. End-to-end multi-source + multi-agent rollout_loop & metrics
# ---------------------------------------------------------------------------


class TestMultiSourceMultiAgentRolloutLoop:
    """End-to-end async rollout_loop + collector + pause/resume/metrics tests."""

    def test_rollout_loop_with_two_sources_different_agents_and_group_sizes(self):
        cfg = _make_config(
            ds_prompts=(1, 2),
            ds_trajs=(2, 3),
            ds_agents=["agent_a", "agent_b"],
            sliding_window="windowed-fifo",
            stale_steps=1,
            mini_batch_size=8,
            partial=True,
        )
        traj_queue = TrajQueue(group_sizes={0: 2, 1: 3})
        counters = {0: 0, 1: 0}
        agent_by_ds = {0: "agent_a", 1: "agent_b"}
        group_size_by_ds = {0: 2, 1: 3}

        def make_ds(ds_idx):
            ds = Mock()
            ds.ds_index = ds_idx
            ds.buffer = []
            ds.get_buffer_length = Mock(side_effect=lambda: len(ds.buffer))
            ds.add = Mock(side_effect=lambda gs: ds.buffer.extend(gs))

            def _get(num, step):
                taken, ds.buffer = ds.buffer[:num], ds.buffer[num:]
                groups = list(taken)
                while len(groups) < num:
                    idx = counters[ds_idx]
                    counters[ds_idx] += 1
                    groups.append(
                        _make_group(
                            f"epoch0_step{step}_ds{ds_idx}_prompt{idx}",
                            ds_index=ds_idx,
                            num_trajs=group_size_by_ds[ds_idx],
                            start_version=step,
                            end_version=step,
                            agent_tag=agent_by_ds[ds_idx],
                        )
                    )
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

        sampler = RolloutSampler(cfg, [make_ds(0), make_ds(1)], agentflow)
        loop_thread = threading.Thread(
            target=lambda: asyncio.run(sampler.rollout_loop()),
            daemon=True,
        )
        loop_thread.start()

        tracked = []

        def _fake_track(metrics, step):
            tracked.append((step, dict(metrics)))

        async def _run():
            batch = await sampler(step=0)
            assert len(batch) == 3
            ds0_batch = [g for g in batch if g.trajectories[0].ds_index == 0]
            ds1_batch = [g for g in batch if g.trajectories[0].ds_index == 1]
            assert len(ds0_batch) == 1
            assert len(ds1_batch) == 2
            assert all(t.metadata["agent"] == "agent_a" for g in ds0_batch for t in g.trajectories)
            assert all(t.metadata["agent"] == "agent_b" for g in ds1_batch for t in g.trajectories)
            assert all(len(g.trajectories) == 2 for g in ds0_batch)
            assert all(len(g.trajectories) == 3 for g in ds1_batch)

            sampler.on_step_trained([g.prompt_id for g in batch])

            with patch("coda.controller.rollout_sampler.track", side_effect=_fake_track):
                sampler.pause()
            assert sampler.is_paused() is True

            sampler.resume()
            assert sampler.step == 1
            assert sampler._staleness_guards[0]._now_version == 1
            assert sampler._staleness_guards[1]._now_version == 1

            sampler.stop()

        try:
            asyncio.run(_run())
        finally:
            sampler.stop()
            loop_thread.join(timeout=5.0)
            assert not loop_thread.is_alive()

        # _flush_rollout_metrics emitted global + per-DS ready_groups and staleness stats.
        assert tracked
        _, metrics = tracked[-1]
        assert "rollout/ready_groups" in metrics
        assert "rollout_per_ds/ds0_ready_groups" in metrics
        assert "rollout_per_ds/ds1_ready_groups" in metrics
        assert metrics["rollout/staleness_max"] == 0.0
        assert "rollout_per_ds/ds0_reward_mean" in metrics
        assert "rollout_per_ds/ds1_reward_mean" in metrics


# ---------------------------------------------------------------------------
# 5. Trainer._validate_config() and Trainer.save_ckpt()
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
        cfg = _make_config(ds_prompts=(2, 4), ds_trajs=(2, 2), mini_batch_size=6, stale_steps=1)
        trainer = self._make_bare_trainer(cfg, dp_size=1)
        # total_trajs = 2*2 + 4*2 = 12; num_mini_batch = 12 // 6 = 2; 2 % 2 == 0 and 4 % 2 == 0.
        trainer._validate_config()

    @pytest.mark.parametrize("stale_steps", [0.5, 1.5])
    def test_validate_config_rejects_fractional_stale_steps_multi_ds(self, stale_steps):
        cfg = _make_config(ds_prompts=(2, 2), mini_batch_size=8, stale_steps=stale_steps)
        with pytest.raises(ValueError, match="must be an integer"):
            self._make_bare_trainer(cfg)._validate_config()

    @pytest.mark.parametrize("stale_steps", [0, 1, 2.0])
    def test_validate_config_accepts_integral_stale_steps_multi_ds(self, stale_steps):
        cfg = _make_config(ds_prompts=(2, 2), mini_batch_size=8, stale_steps=stale_steps)
        self._make_bare_trainer(cfg)._validate_config()

    def test_validate_config_still_checks_colocate_oversample_and_run_mode(self):
        cfg_colocate = _make_config(ds_prompts=(2, 2), mini_batch_size=8, colocate=True)
        with pytest.raises(ValueError, match="colocate"):
            self._make_bare_trainer(cfg_colocate)._validate_config()

        cfg_oversample = _make_config(ds_prompts=(2, 2), mini_batch_size=8, num_oversample=1)
        with pytest.raises(ValueError, match="num_oversample"):
            self._make_bare_trainer(cfg_oversample)._validate_config()

        for bad_mode in ("rollout-only", "train-only"):
            cfg_mode = _make_config(ds_prompts=(2, 2), mini_batch_size=8, run_mode=bad_mode)
            with pytest.raises(ValueError, match="rollout_only or train_only"):
                self._make_bare_trainer(cfg_mode)._validate_config()

    def test_save_ckpt_partitions_ready_groups_by_ds_index(self):
        cfg = _make_config(ds_prompts=(2, 3))
        trainer = self._make_bare_trainer(cfg)

        g0_a = _make_group("epoch0_step0_ds0_prompt0", ds_index=0)
        g0_b = _make_group("epoch0_step0_ds0_prompt1", ds_index=0)
        g1_a = _make_group("epoch0_step0_ds1_prompt0", ds_index=1)

        trainer.rollout_sampler = Mock()
        trainer.rollout_sampler.snapshot_trainable_groups = Mock(return_value=[g0_a, g1_a, g0_b])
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
