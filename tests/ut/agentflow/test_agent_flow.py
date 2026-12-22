"""Unit tests for AgentFlow.generate() and _run_trajectory()."""

import asyncio
import tempfile
import os
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch, call

import httpx
import pytest
from omegaconf import OmegaConf

from coda.agentflow.agent_flow import AgentFlow, check_keepalive_config
from coda.agentflow.trajectory_store import FloatSeq, Trajectory, TrajectoryStatus, Segment, Triplet, TrajectoryStore
from coda.agentflow.utils import CONTEXT_LENGTH_EXCEEDED
from coda.reward.reward import Reward


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

def _make_config(rollout_mode: str = "single_turn", retry_limit: int = 1) -> MagicMock:
    """Return a minimal mock config accepted by AgentFlow.__init__."""
    cfg = MagicMock()
    cfg.rollout.retry_limit = retry_limit
    cfg.rollout.partial = False
    cfg.rollout.mask_offpolicy_in_partial_rollout = False
    cfg.rollout.eval.temperature = None
    cfg.agentflow.router.accumulate_reasoning = False
    cfg.agentflow.router.ip = "127.0.0.1"
    cfg.agentflow.router.port = 9999
    cfg.agentflow.router.proxy_timeout_seconds = 30
    cfg.agentflow.router.max_connections = 100
    cfg.agentflow.router.abort_timeout_seconds = 600
    cfg.agentflow.router.agent_server_keepalive_seconds = 30
    cfg.agentflow.router.agent_client_keepalive_seconds = 10
    cfg.agentflow.router.rollout_client_keepalive_seconds = 10
    cfg.rollout.env_vars.SGLANG_TIMEOUT_KEEP_ALIVE = "30"
    # Keep agents in the driver process. Left unset, a MagicMock attribute would read
    # as a worker count and start Ray actors.
    cfg.agentflow.agent_workers = 0
    cfg.agentflow.agent.name = "dummy_agent" if rollout_mode == "multi_turn" else ""
    cfg.agentflow.tokenizer = MagicMock()
    cfg.agentflow.dump_trajectory_path = ""
    cfg.hf_model_path = "/fake/model"
    cfg.trainer.use_rollout_routing_replay = False
    cfg.trainer.temperature = 1.0

    # data_sources[0] must expose real values for .get()/getattr access.
    ds = OmegaConf.create({
        "agent": {"name": "dummy_agent" if rollout_mode == "multi_turn" else ""},
        "reward": {"group_rm": False},
        "sandbox": {"type": "none", "max_concurrency": 0},
        "max_response_len_per_trajectory": 512,
        "completion_params": {},
        "num_trajectories_per_prompt": 8,
    })
    cfg.data_sources = [ds]
    return cfg


def _make_trajectory(tid: str, status: TrajectoryStatus = TrajectoryStatus.PENDING) -> Trajectory:
    return Trajectory(
        trajectory_id=tid,
        prompt=[{"role": "user", "content": "hello"}],
        label="correct",
        attempt_id=0,
        status=status,
    )


def _make_agent_flow(rollout_mode: str = "single_turn", retry_limit: int = 1,
                     reward_fn=None) -> AgentFlow:
    """Construct an AgentFlow with all heavy side-effects patched out."""
    cfg = _make_config(rollout_mode=rollout_mode, retry_limit=retry_limit)

    with (
        patch("coda.agentflow.agent_flow.create_tokenizer_manager") as mock_tok,
        patch("coda.agentflow.agent_worker.create_reward_fn", return_value=reward_fn),
        patch("coda.agentflow.agent_worker.get_agent_class", return_value=MagicMock()),
        patch("coda.agentflow.router.router.Router") as mock_router_cls,
    ):
        mock_tok_inst = MagicMock()
        mock_tok_inst.tokenizer.__class__.__name__ = "FakeTok"
        mock_tok_inst.mode = "sync"
        mock_tok_inst.num_workers = 1
        mock_tok.return_value = mock_tok_inst

        mock_router_cls.return_value = MagicMock()

        af = AgentFlow(cfg)
        af.traj_queue = MagicMock()

    # Control-plane requests (abort / session / wait) go through the shared
    # `_control_client`; replace it with an AsyncMock so those assertions are
    # transparent. The generation hot path uses the shared `_generate_client`
    # (see `_patch_generation_client`), which is patched per-test.
    af._control_client = AsyncMock()
    return af


@contextmanager
def _patch_generation_client(af, post=None):
    """Install a mock shared generation client on ``af`` for ``_execute_single_turn``.

    Yields the mock client so tests can set/assert on ``.post``.
    """
    client = AsyncMock()
    if post is not None:
        client.post = post
    af._generate_client = client
    yield client


# ---------------------------------------------------------------------------
# __init__: invalid rollout_mode
# ---------------------------------------------------------------------------

class TestInit:
    def test_multi_turn_initializes_agent_class(self):
        """multi_turn mode should call get_agent_class and store it per data source."""
        af = _make_agent_flow(rollout_mode="multi_turn")
        assert af.ds_agent_classes[0] is not None

    def test_single_turn_has_no_agent_class(self):
        """Single-turn data sources have no agent, so the agent class stays None."""
        af = _make_agent_flow(rollout_mode="single_turn")
        assert af.ds_agent_classes[0] is None

    def test_reward_fn_stored_when_configured(self):
        """If create_reward_fn returns a non-None value, it should be stored per data source."""
        fake_fn = MagicMock()
        af = _make_agent_flow(reward_fn=fake_fn)
        assert af.ds_reward_fns[0] is fake_fn

    def test_sandbox_clients_are_selected_by_data_source(self):
        cfg = _make_config(rollout_mode="multi_turn")
        cfg.data_sources = [
            OmegaConf.create({**dict(cfg.data_sources[0]), "sandbox": {"type": "docker", "host": "one", "max_concurrency": 0}}),
            OmegaConf.create({**dict(cfg.data_sources[0]), "sandbox": {"type": "docker", "host": "two", "max_concurrency": 0}}),
            OmegaConf.create({**dict(cfg.data_sources[0]), "sandbox": {"type": "none", "max_concurrency": 0}}),
        ]
        first, second = MagicMock(), MagicMock()

        with (
            patch("coda.agentflow.agent_flow.create_tokenizer_manager") as mock_tok,
            patch("coda.agentflow.agent_worker.create_reward_fn", return_value=None),
            patch("coda.agentflow.agent_worker.get_agent_class", return_value=MagicMock()),
            patch("coda.agentflow.agent_worker.create_sandbox_client", side_effect=[first, second, None]) as create,
            patch("coda.agentflow.router.router.Router"),
        ):
            mock_tok.return_value = MagicMock(mode="sync", num_workers=1)
            af = AgentFlow(cfg)

        assert af.ds_sandbox_clients == {0: first, 1: second, 2: None}
        assert create.call_count == 3


# ---------------------------------------------------------------------------
# generate(): routing by status
# ---------------------------------------------------------------------------

class TestGenerateRouting:
    """generate() should dispatch tasks correctly based on trajectory status."""

    @pytest.mark.asyncio
    async def test_pending_trajectory_calls_run_trajectory(self):
        af = _make_agent_flow()
        traj = _make_trajectory("t1", TrajectoryStatus.PENDING)
        expected_reward = Reward(final_reward=1.0, is_valid=True)

        with patch.object(af, "_run_trajectory", new_callable=AsyncMock, return_value=expected_reward):
            rewards = await af.generate([traj])

        assert len(rewards) == 1
        assert rewards[0].final_reward == 1.0

    @pytest.mark.asyncio
    async def test_pending_already_in_store_skips_add(self):
        """If trajectory is already registered in the store, generate() should not re-add it."""
        af = _make_agent_flow()
        traj = _make_trajectory("t1", TrajectoryStatus.PENDING)
        af.trajectory_store.add(traj.trajectory_id, traj)

        with patch.object(af.trajectory_store, "add") as mock_add:
            with patch.object(af, "_run_trajectory", new_callable=AsyncMock,
                              return_value=Reward(final_reward=0.5)):
                await af.generate([traj])
        mock_add.assert_not_called()

    @pytest.mark.asyncio
    async def test_completed_trajectory_calls_reemit(self):
        af = _make_agent_flow()
        traj = _make_trajectory("t1", TrajectoryStatus.COMPLETED)
        traj.reward = 0.8
        expected_reward = Reward(final_reward=0.8, is_valid=True)

        with patch.object(af, "_reemit_existing", new_callable=AsyncMock, return_value=expected_reward):
            rewards = await af.generate([traj])

        assert rewards[0].final_reward == 0.8

    @pytest.mark.asyncio
    async def test_failed_trajectory_calls_reemit(self):
        af = _make_agent_flow()
        traj = _make_trajectory("t1", TrajectoryStatus.FAILED)
        traj.reward = 0.0

        with patch.object(af, "_reemit_existing", new_callable=AsyncMock,
                          return_value=Reward(final_reward=0.0, is_valid=False)):
            rewards = await af.generate([traj])

        assert rewards[0].is_valid is False

    @pytest.mark.asyncio
    async def test_generating_status_raises(self):
        af = _make_agent_flow()
        traj = _make_trajectory("t1", TrajectoryStatus.GENERATING)

        with pytest.raises(ValueError, match="unsupported input status"):
            await af.generate([traj])

    @pytest.mark.asyncio
    async def test_task_exception_returns_zero_reward(self):
        """If _run_trajectory raises, generate() should return Reward(0, invalid)."""
        af = _make_agent_flow()
        traj = _make_trajectory("t1")

        async def _boom(_traj):
            raise RuntimeError("boom")

        with patch.object(af, "_run_trajectory", side_effect=_boom):
            rewards = await af.generate([traj])

        assert rewards[0].final_reward == 0.0
        assert rewards[0].is_valid is False


# ---------------------------------------------------------------------------
# generate(): multiple trajectories
# ---------------------------------------------------------------------------

class TestGenerateMultiple:
    @pytest.mark.asyncio
    async def test_rewards_order_preserved(self):
        """Rewards must be returned in the same order as input trajectories."""
        af = _make_agent_flow()
        trajs = [_make_trajectory(f"t{i}") for i in range(3)]
        rewards_map = {
            "t0": Reward(final_reward=0.1),
            "t1": Reward(final_reward=0.5),
            "t2": Reward(final_reward=0.9),
        }

        async def _fake_run(traj: Trajectory) -> Reward:
            return rewards_map[traj.trajectory_id]

        with patch.object(af, "_run_trajectory", side_effect=_fake_run):
            rewards = await af.generate(trajs)

        assert [r.final_reward for r in rewards] == [0.1, 0.5, 0.9]

    @pytest.mark.asyncio
    async def test_empty_trajectories_returns_empty(self):
        af = _make_agent_flow()
        rewards = await af.generate([])
        assert rewards == []


# ---------------------------------------------------------------------------
# _run_trajectory()
# ---------------------------------------------------------------------------

class TestRunTrajectory:
    @pytest.mark.asyncio
    async def test_receives_trajectory_directly(self):
        """_run_trajectory must accept a Trajectory object (not index+list)."""
        af = _make_agent_flow()
        af.ds_configs[0] = {"agent": {}}
        traj = _make_trajectory("t1")

        expected = Reward(final_reward=0.7, is_valid=True)
        with patch.object(af, "_execute_single_turn", new_callable=AsyncMock, return_value=expected):
            with patch.object(af, "_post_process_reward", return_value=traj):
                with patch.object(af, "_emit_terminal_trajectory", new_callable=AsyncMock):
                    with patch.object(af, "_router_session_request", new_callable=AsyncMock):
                        af.trajectory_store.add(traj.trajectory_id, traj)
                        reward = await af._run_trajectory(traj)

        assert reward.final_reward == 0.7

    @pytest.mark.asyncio
    async def test_multi_turn_dispatches_to_execute_multi_turn(self):
        """In multi_turn mode, _run_trajectory calls _execute_multi_turn."""
        af = _make_agent_flow(rollout_mode="multi_turn")
        af.ds_configs[0] = {"agent": {"name": "dummy_agent"}}
        traj = _make_trajectory("t1")

        expected = Reward(final_reward=0.5, is_valid=True)
        with patch.object(af, "_execute_multi_turn", new_callable=AsyncMock, return_value=expected):
            with patch.object(af, "_post_process_reward", return_value=traj):
                with patch.object(af, "_emit_terminal_trajectory", new_callable=AsyncMock):
                    with patch.object(af, "_router_session_request", new_callable=AsyncMock):
                        af.trajectory_store.add(traj.trajectory_id, traj)
                        reward = await af._run_trajectory(traj)

        assert reward.final_reward == 0.5

    @pytest.mark.asyncio
    async def test_terminal_traj_none_skips_emit(self):
        """When _post_process_reward returns None, _emit_terminal_trajectory must NOT be called."""
        af = _make_agent_flow()
        af.ds_configs[0] = {"agent": {}}
        traj = _make_trajectory("t1")

        with patch.object(af, "_execute_single_turn", new_callable=AsyncMock,
                          return_value=Reward(final_reward=0.3)):
            with patch.object(af, "_post_process_reward", return_value=None):
                with patch.object(af, "_emit_terminal_trajectory", new_callable=AsyncMock) as mock_emit:
                    with patch.object(af, "_router_session_request", new_callable=AsyncMock):
                        af.trajectory_store.add(traj.trajectory_id, traj)
                        await af._run_trajectory(traj)

        mock_emit.assert_not_called()

    @pytest.mark.asyncio
    async def test_retry_on_failure(self):
        """_run_trajectory should retry up to retry_limit times on exception."""
        af = _make_agent_flow(retry_limit=3)
        af.ds_configs[0] = {"agent": {}}
        traj = _make_trajectory("t1")
        call_count = 0

        async def _flaky(_traj, _attempt_id):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise ValueError("transient error")
            return Reward(final_reward=1.0, is_valid=True)

        with patch.object(af, "_execute_single_turn", side_effect=_flaky):
            with patch.object(af, "_post_process_reward", return_value=traj):
                with patch.object(af, "_emit_terminal_trajectory", new_callable=AsyncMock):
                    with patch.object(af, "_router_session_request", new_callable=AsyncMock) as mock_session:
                        af.trajectory_store.add(traj.trajectory_id, traj)
                        reward = await af._run_trajectory(traj)

        assert reward.final_reward == 1.0
        assert call_count == 3
        assert mock_session.await_args_list == [
            call("POST", "/abort_session", "t1", 0),
            call("POST", "/abort_session", "t1", 1),
            call("DELETE", "/release_session", "t1", 2),
        ]

    @pytest.mark.asyncio
    async def test_all_retries_exhausted_returns_zero(self):
        """When every attempt fails, _run_trajectory returns Reward(0, invalid)."""
        af = _make_agent_flow(retry_limit=2)
        af.ds_configs[0] = {"agent": {}}
        traj = _make_trajectory("t1")

        async def _always_fail(_traj, _attempt_id):
            raise ValueError("always fails")

        with patch.object(af, "_execute_single_turn", side_effect=_always_fail):
            with patch.object(af, "_emit_terminal_trajectory", new_callable=AsyncMock):
                with patch.object(af, "_router_session_request", new_callable=AsyncMock) as mock_session:
                    af.trajectory_store.add(traj.trajectory_id, traj)
                    reward = await af._run_trajectory(traj)

        assert reward.final_reward == 0.0
        assert reward.is_valid is False
        assert mock_session.await_args_list == [
            call("POST", "/abort_session", "t1", 0),
            call("POST", "/abort_session", "t1", 1),
        ]

    def test_prepare_attempt_template_masks_partial_resume_tokens(self):
        """Partial rollout resume should exclude old generated tokens when configured."""
        af = AgentFlow.__new__(AgentFlow)
        af.partial_rollout_enabled = True
        af.mask_offpolicy_in_partial_rollout = True
        traj = _make_trajectory("t1", TrajectoryStatus.PENDING)
        traj.loss_masks = [1, 1, 1, 1]
        traj.rollout_log_probs = [-0.1, -0.2, 0.0, -0.3]
        traj.rollout_weight_versions = [0, 0, -1, 0]

        attempt = af._prepare_attempt_template(traj)

        assert attempt.loss_masks == [0, 0, 0, 0]
        assert len(attempt.loss_masks) == len(attempt.rollout_log_probs)
        assert traj.loss_masks == [1, 1, 1, 1]

    def test_prepare_attempt_template_rejects_misaligned_partial_masks(self):
        """Partial rollout mask rewrite requires response-space arrays to be aligned."""
        af = AgentFlow.__new__(AgentFlow)
        af.partial_rollout_enabled = True
        af.mask_offpolicy_in_partial_rollout = True
        traj = _make_trajectory("t1", TrajectoryStatus.PENDING)
        traj.loss_masks = [1]
        traj.rollout_log_probs = [-0.1, -0.2]

        with pytest.raises(ValueError, match="loss_masks length"):
            af._prepare_attempt_template(traj)

    def test_prepare_attempt_template_rejects_misaligned_weight_versions(self):
        """Misaligned rollout_weight_versions should raise ValueError."""
        af = AgentFlow.__new__(AgentFlow)
        af.partial_rollout_enabled = True
        af.mask_offpolicy_in_partial_rollout = True
        traj = _make_trajectory("t1", TrajectoryStatus.PENDING)
        traj.loss_masks = [1, 1]
        traj.rollout_log_probs = [-0.1, -0.2]
        traj.rollout_weight_versions = [0]  # length mismatch

        with pytest.raises(ValueError, match="rollout_weight_versions length"):
            af._prepare_attempt_template(traj)

    def test_prepare_attempt_template_keeps_masks_when_switch_disabled(self):
        """Default behavior should not change existing partial-rollout masks."""
        af = AgentFlow.__new__(AgentFlow)
        af.partial_rollout_enabled = True
        af.mask_offpolicy_in_partial_rollout = False
        traj = _make_trajectory("t1", TrajectoryStatus.ABORTED)
        traj.loss_masks = [1, 1, 1]

        attempt = af._prepare_attempt_template(traj)

        assert attempt.loss_masks == [1, 1, 1]


# ---------------------------------------------------------------------------
# abort()
# ---------------------------------------------------------------------------

class TestAbort:
    @pytest.mark.asyncio
    async def test_abort_all_calls_abort_all_workers(self):
        """abort() with no args should abort workers, then wait for Router requests."""
        af = _make_agent_flow()
        traj = _make_trajectory("t1")
        af.trajectory_store.add(traj.trajectory_id, traj)

        af._control_client.post = AsyncMock(return_value=MagicMock(status_code=200, json=lambda: {}))
        await af.abort()

        af._control_client.post.assert_has_awaits([
            call(f"{af.router_url}/abort_all_workers"),
            call(f"{af.router_url}/wait_inflight_requests_complete"),
        ])

    @pytest.mark.asyncio
    async def test_abort_all_marks_generating_as_aborted(self):
        """abort() should mark GENERATING trajectories as ABORTED."""
        af = _make_agent_flow()
        traj = _make_trajectory("t1", TrajectoryStatus.GENERATING)
        af.trajectory_store.add(traj.trajectory_id, traj)

        af._control_client.post = AsyncMock(return_value=MagicMock(status_code=200, json=lambda: {}))
        with patch.object(af, "_emit_terminal_trajectory", new_callable=AsyncMock) as mock_emit:
            await af.abort()

        # _emit_terminal_trajectory is mocked so the store is not deleted, but the
        # trajectory must have been marked ABORTED and passed to emit.
        mock_emit.assert_called_once()
        emitted: Trajectory = mock_emit.call_args[0][0]
        assert emitted.status == TrajectoryStatus.ABORTED

    @pytest.mark.asyncio
    async def test_abort_all_skips_completed(self):
        """abort() should not re-emit already COMPLETED trajectories."""
        af = _make_agent_flow()
        traj = _make_trajectory("t1", TrajectoryStatus.COMPLETED)
        af.trajectory_store.add(traj.trajectory_id, traj)

        af._control_client.post = AsyncMock(return_value=MagicMock(status_code=200, json=lambda: {}))
        with patch.object(af, "_emit_terminal_trajectory", new_callable=AsyncMock) as mock_emit:
            await af.abort()

        mock_emit.assert_not_called()

    @pytest.mark.asyncio
    async def test_abort_all_workers_exception_is_raised(self):
        """abort() should fail fast if the router abort-all call fails."""
        af = _make_agent_flow()
        af._control_client.post = AsyncMock(side_effect=Exception("network error"))

        with pytest.raises(Exception, match="network error"):
            await af.abort()

    @pytest.mark.asyncio
    async def test_abort_all_workers_http_error_is_raised(self):
        """abort() should fail fast if the router reports abort-all failure."""
        af = _make_agent_flow()
        request = httpx.Request("POST", f"{af.router_url}/abort_all_workers")
        response = httpx.Response(
            status_code=503,
            json={"status": "failed"},
            request=request,
        )
        af._control_client.post = AsyncMock(return_value=response)

        with pytest.raises(httpx.HTTPStatusError):
            await af.abort()

    @pytest.mark.asyncio
    async def test_cancels_active_tasks(self):
        """abort() must cancel every task registered in _active_tasks."""
        af = _make_agent_flow()
        af._control_client.post = AsyncMock(return_value=MagicMock(status_code=200, json=lambda: {}))

        async def _never_ending():
            await asyncio.sleep(3600)

        task = asyncio.create_task(_never_ending())
        af._active_tasks.add(task)

        await af.abort()

        assert task.cancelled()

    @pytest.mark.asyncio
    async def test_waits_for_inflight_queue_write_futures(self):
        """abort() must await any in-flight trajectory-queue write futures before returning."""
        af = _make_agent_flow()
        af._control_client.post = AsyncMock(return_value=MagicMock(status_code=200, json=lambda: {}))

        write_done = False

        async def _slow_write():
            nonlocal write_done
            await asyncio.sleep(0.01)
            write_done = True

        fut = asyncio.ensure_future(_slow_write())
        af._inflight_queue_write_futures.add(fut)

        await af.abort()

        assert write_done is True

    @pytest.mark.asyncio
    async def test_cancelled_emit_write_still_lands_before_abort_returns(self):
        """Cancelling an emit mid-write must not cancel the write, and abort() must wait for it."""
        import threading

        af = _make_agent_flow()
        af._control_client.post = AsyncMock(return_value=MagicMock(status_code=200, json=lambda: {}))
        started, release = threading.Event(), threading.Event()
        added = []

        def _blocking_add(traj):
            started.set()
            release.wait(timeout=5)
            added.append(traj.trajectory_id)

        af.traj_queue.add = _blocking_add
        emit = asyncio.create_task(af._emit_terminal_trajectory(_completed("t1")))
        while not started.is_set():
            await asyncio.sleep(0.001)
        emit.cancel()
        with pytest.raises(asyncio.CancelledError):
            await emit

        threading.Timer(0.05, release.set).start()
        await af.abort()

        assert added == ["t1"]

    @pytest.mark.asyncio
    async def test_calls_wait_inflight_requests_complete(self):
        """abort() step 4 must call the router's wait_inflight_requests_complete endpoint."""
        af = _make_agent_flow()
        af._control_client.post = AsyncMock(return_value=MagicMock(status_code=200, json=lambda: {}))

        await af.abort()

        posted_urls = [c.args[0] for c in af._control_client.post.await_args_list]
        assert f"{af.router_url}/wait_inflight_requests_complete" in posted_urls

    @pytest.mark.asyncio
    async def test_wait_inflight_requests_complete_failure_is_raised(self):
        """A failure waiting for inflight Router requests must propagate."""
        af = _make_agent_flow()

        async def _post(url, *args, **kwargs):
            if url.endswith("/abort_all_workers"):
                return MagicMock(status_code=200, json=lambda: {})
            raise RuntimeError("router unreachable")

        af._control_client.post = AsyncMock(side_effect=_post)

        with pytest.raises(RuntimeError, match="router unreachable"):
            await af.abort()

    @pytest.mark.asyncio
    async def test_skips_already_aborted_trajectories(self):
        """abort() should not re-emit trajectories already marked ABORTED."""
        af = _make_agent_flow()
        traj = _make_trajectory("t1", TrajectoryStatus.ABORTED)
        af.trajectory_store.add(traj.trajectory_id, traj)

        af._control_client.post = AsyncMock(return_value=MagicMock(status_code=200, json=lambda: {}))
        with patch.object(af, "_emit_terminal_trajectory", new_callable=AsyncMock) as mock_emit:
            await af.abort()

        mock_emit.assert_not_called()

    @pytest.mark.asyncio
    async def test_marks_multiple_pending_trajectories_aborted(self):
        """abort() must mark every non-terminal trajectory in the store as ABORTED."""
        af = _make_agent_flow()
        traj1 = _make_trajectory("t1", TrajectoryStatus.GENERATING)
        traj2 = _make_trajectory("t2", TrajectoryStatus.PENDING)
        af.trajectory_store.add(traj1.trajectory_id, traj1)
        af.trajectory_store.add(traj2.trajectory_id, traj2)

        af._control_client.post = AsyncMock(return_value=MagicMock(status_code=200, json=lambda: {}))
        with patch.object(af, "_emit_terminal_trajectory", new_callable=AsyncMock) as mock_emit:
            await af.abort()

        assert mock_emit.await_count == 2
        emitted_ids = {c.args[0].trajectory_id for c in mock_emit.await_args_list}
        assert emitted_ids == {"t1", "t2"}


# ---------------------------------------------------------------------------
# clear()
# ---------------------------------------------------------------------------

class TestClear:
    @pytest.mark.asyncio
    async def test_clear_empties_store(self):
        af = _make_agent_flow()
        traj = _make_trajectory("t1")
        af.trajectory_store.add(traj.trajectory_id, traj)

        with patch.object(af._resources, "aclose", new_callable=AsyncMock):
            await af.clear()

        assert af.trajectory_store.trajectory_data == {}

    @pytest.mark.asyncio
    async def test_clear_releases_pool(self):
        af = _make_agent_flow()
        client = MagicMock()
        af.ds_sandbox_clients[0] = client
        af._sandbox_ids["t1"] = "sandbox-1"
        af._sandbox_ds_indices["t1"] = 0
        af.trajectory_store.add("t1", _make_trajectory("t1"))

        with (
            patch.object(af, "_release_sandbox", wraps=af._release_sandbox) as release_mock,
            patch.object(af._resources, "aclose", new_callable=AsyncMock),
        ):
            await af.clear()

        release_mock.assert_awaited_once_with("t1")
        client.delete.assert_called_once_with("sandbox-1")
        assert af._sandbox_ids == {}


# ---------------------------------------------------------------------------
# _post_process_reward()
# ---------------------------------------------------------------------------

class TestPostProcessReward:
    def _setup(self, rollout_log_probs=None):
        af = _make_agent_flow()
        traj = _make_trajectory("t1")
        if rollout_log_probs is not None:
            traj.rollout_log_probs = rollout_log_probs
        af.trajectory_store.add(traj.trajectory_id, traj)
        return af, traj

    def test_sets_reward_and_completed(self):
        af, traj = self._setup()
        reward = Reward(final_reward=0.9, is_valid=True)
        result = af._post_process_reward(traj.trajectory_id, 0, reward)
        assert result is not None
        assert result.reward == 0.9
        assert result.status == TrajectoryStatus.COMPLETED

    def test_invalid_reward_sets_masked_out(self):
        af, traj = self._setup()
        reward = Reward(final_reward=0.0, is_valid=False)
        result = af._post_process_reward(traj.trajectory_id, 0, reward)
        assert result.masked_out is True

    @pytest.mark.parametrize("final_reward,expected", [(1.0, True), (0.0, False), (-1.0, False)])
    def test_is_correct_falls_back_to_reward_sign(self, final_reward, expected):
        """An unjudged reward derives correctness from the sign of final_reward."""
        af, traj = self._setup()
        result = af._post_process_reward(traj.trajectory_id, 0, Reward(final_reward=final_reward))
        assert result.is_correct is expected

    @pytest.mark.parametrize("final_reward,is_correct", [(-1.0, True), (5.0, False)])
    def test_explicit_is_correct_overrides_reward_sign(self, final_reward, is_correct):
        """Shaping can make the sign misleading, so an explicit verdict must win."""
        af, traj = self._setup()
        reward = Reward(final_reward=final_reward, is_correct=is_correct)
        result = af._post_process_reward(traj.trajectory_id, 0, reward)
        assert result.is_correct is is_correct

    def test_extra_info_merged_into_metadata(self):
        af, traj = self._setup()
        reward = Reward(final_reward=1.0, is_valid=True, extra_info={"key": "val"})
        result = af._post_process_reward(traj.trajectory_id, 0, reward)
        assert result.metadata.get("key") == "val"

    def test_token_rewards_set_from_log_probs(self):
        af, traj = self._setup(rollout_log_probs=[-0.1, -0.2, -0.3])
        reward = Reward(final_reward=0.5, is_valid=True)
        result = af._post_process_reward(traj.trajectory_id, 0, reward)
        assert len(result.token_rewards) == 3
        assert result.token_rewards[-1] == 0.5
        assert result.token_rewards[0] == 0.0

    def test_completion_rewards_assigned_to_triplets(self):
        af, traj = self._setup()
        seg = Segment(triplets=[
            Triplet(token_start=0, token_end=2, logprob_start=0, logprob_end=2),
            Triplet(token_start=0, token_end=4, logprob_start=2, logprob_end=4),
        ])
        traj.segments = [seg]
        af.trajectory_store.update(traj.trajectory_id, traj)
        reward = Reward(final_reward=1.0, is_valid=True, completion_rewards=[0.3, 0.7])
        result = af._post_process_reward(traj.trajectory_id, 0, reward)
        assert result.segments[0].triplets[0].reward == 0.3
        assert result.segments[0].triplets[1].reward == 0.7

    def test_completion_rewards_length_mismatch_raises(self):
        af, traj = self._setup()
        seg = Segment(triplets=[
            Triplet(token_start=0, token_end=2, logprob_start=0, logprob_end=2),
        ])
        traj.segments = [seg]
        af.trajectory_store.update(traj.trajectory_id, traj)
        reward = Reward(final_reward=1.0, is_valid=True, completion_rewards=[0.3, 0.7])
        with pytest.raises(ValueError, match="completion_rewards length"):
            af._post_process_reward(traj.trajectory_id, 0, reward)

    def test_returns_none_when_not_in_store(self):
        af = _make_agent_flow()
        reward = Reward(final_reward=1.0, is_valid=True)
        result = af._post_process_reward("nonexistent", 0, reward)
        assert result is None

    def test_dumps_trajectory_when_path_configured(self):
        af, traj = self._setup()
        af.config.agentflow.dump_trajectory_path = "/tmp/fake_dump"
        reward = Reward(final_reward=1.0, is_valid=True)
        with patch.object(af, "_dump_trajectory") as mock_dump:
            af._post_process_reward(traj.trajectory_id, 0, reward)
        mock_dump.assert_called_once()

    def test_dumps_for_group_rm_data_source_too(self):
        af, traj = self._setup()
        af.config.agentflow.dump_trajectory_path = "/tmp/fake_dump"
        af.traj_queue.group_rm_ds = {traj.ds_index}
        reward = Reward(final_reward=1.0, is_valid=True)
        with patch.object(af, "_dump_trajectory") as mock_dump:
            af._post_process_reward(traj.trajectory_id, 0, reward)
        mock_dump.assert_called_once()


# ---------------------------------------------------------------------------
# _dump_trajectory()
# ---------------------------------------------------------------------------

class TestDumpTrajectory:
    def test_writes_json_file(self):
        af = _make_agent_flow()
        traj = _make_trajectory("t1")
        with tempfile.TemporaryDirectory() as tmpdir:
            af._dump_trajectory(traj, tmpdir)
            files = os.listdir(os.path.join(tmpdir, af._run_timestamp))
            assert any("t1" in f for f in files)

    def test_dump_failure_is_logged_not_raised(self, caplog):
        """A dump failure must never abort the rollout, but must leave a trace."""
        import logging

        af = _make_agent_flow()
        traj = _make_trajectory("t1")

        with caplog.at_level(logging.WARNING, logger="coda.agentflow.agent_flow"):
            af._dump_trajectory(traj, "/nonexistent/\x00/path")

        assert caplog.records, "a failed dump must be logged"


# ---------------------------------------------------------------------------
# _emit_terminal_trajectory()
# ---------------------------------------------------------------------------

class TestEmitTerminalTrajectory:
    @pytest.mark.asyncio
    async def test_calls_queue_add_and_deletes_from_store(self):
        af = _make_agent_flow()
        traj = _make_trajectory("t1")
        af.trajectory_store.add(traj.trajectory_id, traj)
        af.traj_queue.add = MagicMock()

        await af._emit_terminal_trajectory(traj)

        af.traj_queue.add.assert_called_once()
        assert "t1" not in af.trajectory_store.trajectory_data

    @pytest.mark.asyncio
    async def test_queued_copy_shares_multimodal_tensors(self):
        import torch

        af = _make_agent_flow()
        traj = _make_trajectory("t1")
        tensors = {"pixel_values": torch.zeros(4, 4), "image_grid_thw": torch.tensor([[1, 2, 2]])}
        traj.multimodal_train_inputs = [{"token_start": 0, "token_end": 4, "tensors": tensors}]
        af.trajectory_store.add(traj.trajectory_id, traj)
        af.traj_queue.add = MagicMock()

        await af._emit_terminal_trajectory(traj)

        queued = af.traj_queue.add.call_args.args[0]
        assert queued.multimodal_train_inputs[0]["tensors"]["pixel_values"] is tensors["pixel_values"]


class TestCopyForQueue:
    def test_text_only_trajectory_is_deep_copied(self):
        traj = _make_trajectory("t1")
        copy = AgentFlow._copy_for_queue(traj)
        assert copy is not traj and copy.trajectory_id == "t1"
        assert copy.multimodal_train_inputs is None

    def test_multimodal_tensors_shared_and_other_fields_deep_copied(self):
        import torch

        traj = _make_trajectory("t1")
        pixel = torch.zeros(4, 4)
        items = [{"token_start": 0, "token_end": 4, "tensors": {"pixel_values": pixel}}]
        traj.multimodal_train_inputs = items

        copy = AgentFlow._copy_for_queue(traj)

        assert copy.multimodal_train_inputs[0]["tensors"]["pixel_values"] is pixel
        assert traj.multimodal_train_inputs is items  # original restored
        assert copy is not traj and copy.tokens is not traj.tokens


# ---------------------------------------------------------------------------
# group_rm
# ---------------------------------------------------------------------------

def _make_group_rm_flow(group_rm) -> AgentFlow:
    """AgentFlow whose ds 0 is scored by ``group_rm`` over groups of 2."""
    from coda.agentflow.trajectory_queue import TrajQueue

    reward_fn = MagicMock()
    reward_fn.group_rm = group_rm
    af = _make_agent_flow(reward_fn=reward_fn)
    af.traj_queue = TrajQueue(group_sizes={0: 2}, group_rm_ds={0})
    return af


def _completed(tid: str) -> Trajectory:
    traj = _make_trajectory(tid, TrajectoryStatus.COMPLETED)
    traj.prompt_id = "p1"
    traj.rollout_log_probs = FloatSeq([0.0, 0.0, 0.0])
    traj.token_rewards = FloatSeq([0.0, 0.0, 0.0])
    return traj


class TestGroupRm:
    @pytest.mark.asyncio
    async def test_scores_group_after_last_emit(self):
        group_rm = AsyncMock(return_value=[
            Reward(final_reward=1.0, extra_info={"rank": 0}), Reward(final_reward=0.0)])
        af = _make_group_rm_flow(group_rm)

        await af._emit_terminal_trajectory(_completed("t1"))
        group_rm.assert_not_called()
        assert af.traj_queue.pop_group() is None

        t2 = _completed("t2")
        t2.is_correct = True  # __call__ verdict, opposite to the group_rm reward sign
        await af._emit_terminal_trajectory(t2)
        group_rm.assert_awaited_once()
        messages, label, contexts = group_rm.await_args.args
        assert len(messages) == 2 and label == "correct"
        assert [c["trajectory_id"] for c in contexts] == ["t1", "t2"]
        assert group_rm.await_args.kwargs["max_tokens"] == 512

        group = af.traj_queue.pop_group()
        t1, t2 = group.trajectories
        # is_correct keeps the __call__ verdict; group_rm rewards are relative scores.
        assert (t1.reward, t1.is_correct, t1.token_rewards) == (1.0, False, [0.0, 0.0, 1.0])
        assert (t2.reward, t2.is_correct) == (0.0, True)
        assert t1.metadata["rank"] == 0 and t1.metadata["group_rm_scored"] is True

    @pytest.mark.asyncio
    async def test_explicit_is_correct_overrides_call_verdict(self):
        group_rm = AsyncMock(return_value=[
            Reward(final_reward=0.0, is_correct=True), Reward(final_reward=1.0, is_correct=False)])
        af = _make_group_rm_flow(group_rm)
        t2 = _completed("t2")
        t2.is_correct = True
        await af._emit_terminal_trajectory(_completed("t1"))
        await af._emit_terminal_trajectory(t2)

        t1, t2 = af.traj_queue.pop_group().trajectories
        assert (t1.is_correct, t2.is_correct) == (True, False)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("result", [
        RuntimeError("judge down"),
        [Reward(final_reward=1.0)],  # wrong length
    ])
    async def test_failure_marks_group_failed(self, result):
        group_rm = AsyncMock(side_effect=result) if isinstance(result, Exception) \
            else AsyncMock(return_value=result)
        af = _make_group_rm_flow(group_rm)

        await af._emit_terminal_trajectory(_completed("t1"))
        await af._emit_terminal_trajectory(_completed("t2"))

        group = af.traj_queue.pop_group()
        assert [t.status for t in group.trajectories] == [TrajectoryStatus.FAILED] * 2

    @pytest.mark.asyncio
    async def test_cancel_releases_claim(self):
        started = asyncio.Event()

        async def slow_group_rm(*args, **kwargs):
            started.set()
            await asyncio.sleep(3600)

        af = _make_group_rm_flow(slow_group_rm)
        await af._emit_terminal_trajectory(_completed("t1"))
        task = asyncio.create_task(af._emit_terminal_trajectory(_completed("t2")))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert af.traj_queue.pop_group() is None
        assert af.traj_queue.claim_group_rm("p1") is not None

    @pytest.mark.asyncio
    async def test_not_triggered_when_disabled(self):
        af = _make_agent_flow()
        af.traj_queue.group_rm_ds = set()
        with patch.object(af, "_run_group_rm", new_callable=AsyncMock) as run_group_rm:
            await af._emit_terminal_trajectory(_completed("t1"))
        run_group_rm.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("group_rm", [
        AsyncMock(return_value=[Reward(final_reward=1.0), Reward(final_reward=0.0)]),
        AsyncMock(side_effect=RuntimeError("judge down")),
    ])
    async def test_appends_group_rm_jsonl(self, group_rm):
        import json
        af = _make_group_rm_flow(group_rm)
        with tempfile.TemporaryDirectory() as tmpdir:
            af.config.agentflow.dump_trajectory_path = tmpdir
            with patch.object(af, "_dump_trajectory") as mock_dump:
                await af._emit_terminal_trajectory(_completed("t1"))
                await af._emit_terminal_trajectory(_completed("t2"))
            mock_dump.assert_not_called()  # full per-trajectory dumps happen in _post_process_reward only
            path = os.path.join(tmpdir, af._run_timestamp, "group_rm.jsonl")
            with open(path, encoding="utf-8") as f:
                records = [json.loads(line) for line in f]
        assert len(records) == 1
        record = records[0]
        assert record["prompt_id"] == "p1"
        assert [t["trajectory_id"] for t in record["trajectories"]] == ["t1", "t2"]
        if group_rm.side_effect is None:
            assert record["status"] == "ok" and record["error"] is None
            assert [t["reward"] for t in record["trajectories"]] == [1.0, 0.0]
            assert [t["is_correct"] for t in record["trajectories"]] == [False, False]
        else:
            assert record["status"] == "failed" and "judge down" in record["error"]
            assert "reward" not in record["trajectories"][0]


# ---------------------------------------------------------------------------
# _reemit_existing()
# ---------------------------------------------------------------------------

class TestReemitExisting:
    @pytest.mark.asyncio
    async def test_returns_reward_from_trajectory(self):
        af = _make_agent_flow()
        traj = _make_trajectory("t1", TrajectoryStatus.COMPLETED)
        traj.reward = 0.6

        with patch.object(af, "_emit_terminal_trajectory", new_callable=AsyncMock):
            reward = await af._reemit_existing(traj)

        assert reward.final_reward == 0.6
        assert reward.is_valid is True

    @pytest.mark.asyncio
    async def test_failed_status_is_not_valid(self):
        af = _make_agent_flow()
        traj = _make_trajectory("t1", TrajectoryStatus.FAILED)
        traj.reward = 0.0

        with patch.object(af, "_emit_terminal_trajectory", new_callable=AsyncMock):
            reward = await af._reemit_existing(traj)

        assert reward.is_valid is False

    @pytest.mark.asyncio
    async def test_releases_pooled_sandbox(self):
        """Re-emitting a terminal trajectory releases its retained sandbox ID."""
        af = _make_agent_flow()
        traj = _make_trajectory("t1", TrajectoryStatus.COMPLETED)
        traj.reward = 1.0
        client = MagicMock()
        af.ds_sandbox_clients[0] = client
        af.trajectory_store.add(traj.trajectory_id, traj)
        af._sandbox_ids[traj.trajectory_id] = "sandbox-1"
        af._sandbox_ds_indices[traj.trajectory_id] = 0

        with patch.object(af, "_emit_terminal_trajectory", new_callable=AsyncMock):
            await af._reemit_existing(traj)

        client.delete.assert_called_once_with("sandbox-1")
        assert traj.trajectory_id not in af._sandbox_ids


# ---------------------------------------------------------------------------
# _router_session_request()
# ---------------------------------------------------------------------------

class TestRouterSessionRequest:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("status_code", [200, 404])
    async def test_expected_status_codes_log_no_warning(self, caplog, status_code):
        """200 and 404 are both normal for release_session (404 = already gone)."""
        import logging

        af = _make_agent_flow()
        resp = MagicMock()
        resp.status_code = status_code
        af._control_client.request = AsyncMock(return_value=resp)

        with caplog.at_level(logging.WARNING, logger="coda.agentflow.agent_flow"):
            await af._router_session_request("DELETE", "/release_session", "t1", 1)

        af._control_client.request.assert_awaited_once()
        assert caplog.records == []

    @pytest.mark.asyncio
    async def test_unexpected_status_code_logs_warning(self, caplog):
        af = _make_agent_flow()
        resp = MagicMock()
        resp.status_code = 500
        af._control_client.request = AsyncMock(return_value=resp)
        import logging
        with caplog.at_level(logging.WARNING, logger="coda.agentflow.agent_flow"):
            await af._router_session_request("DELETE", "/release_session", "t1", 1)
        assert any("Unexpected status" in r.message for r in caplog.records)

    @pytest.mark.asyncio
    async def test_connection_error_is_logged_not_raised(self, caplog):
        """Session cleanup is best-effort; a dead router must not fail the attempt."""
        import logging

        af = _make_agent_flow()
        af._control_client.request = AsyncMock(side_effect=Exception("conn refused"))

        with caplog.at_level(logging.WARNING, logger="coda.agentflow.agent_flow"):
            await af._router_session_request("DELETE", "/release_session", "t1", 1)

        assert any("conn refused" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------------------
# _execute_single_turn(): completion_params forwarding
# ---------------------------------------------------------------------------

class TestExecuteMultiTurn:
    """_execute_multi_turn: sandbox pool reuse/release, keep_sandbox on abort, validation."""

    def _setup(self, partial_rollout_enabled: bool = False):
        af = _make_agent_flow(rollout_mode="multi_turn")
        af.partial_rollout_enabled = partial_rollout_enabled
        ds = OmegaConf.create({
            "agent": {"name": "dummy_agent"},
            "reward": {},
            "sandbox": {"type": "none", "max_concurrency": 0},
            "max_response_len_per_trajectory": 512,
            "completion_params": {"top_p": 0.9},
        })
        af.ds_configs[0] = ds
        af.ds_reward_fns[0] = None
        sandbox_client = MagicMock()
        sandbox_client.create.return_value = "sandbox-1"
        af.ds_sandbox_clients[0] = sandbox_client
        traj = _make_trajectory("t1", TrajectoryStatus.PENDING)
        traj.metadata["docker_image"] = "example/image:latest"
        return af, traj

    def _agent_completing(self, af: AgentFlow, traj: Trajectory, reward: Reward, trainable: bool = True):
        """Wire af.ds_agent_classes[0] so run_trajectory() stores a valid completed attempt."""
        completed = traj.model_copy(deep=True)
        completed.rollout_log_probs = [-0.1] if trainable is not None else []
        completed.segments = [Segment(trainable=trainable)] if trainable is not None else []
        af.trajectory_store.add(traj.trajectory_id, completed)

        agent_instance = MagicMock()
        agent_instance.run_trajectory = AsyncMock(return_value=reward)
        agent_instance.close = AsyncMock()

        def build_agent(**kwargs):
            agent_instance.sandbox_id = kwargs["sandbox_id"]
            return agent_instance

        af.ds_agent_classes[0] = MagicMock(side_effect=build_agent)
        return agent_instance

    async def _run_two_blocking_attempts(self, af: AgentFlow, traj: Trajectory) -> int:
        """Start two concurrent attempts whose agents block; return how many got in before release."""
        traj2 = _make_trajectory("t2", TrajectoryStatus.PENDING)
        traj2.metadata["docker_image"] = "example/image:latest"
        agent_instance = self._agent_completing(af, traj, Reward(final_reward=1.0, is_valid=True))
        completed2 = traj2.model_copy(deep=True)
        completed2.rollout_log_probs = [-0.1]
        completed2.segments = [Segment(trainable=True)]
        af.trajectory_store.add(traj2.trajectory_id, completed2)

        release = asyncio.Event()

        async def blocking_run(_payload):
            await release.wait()
            return Reward(final_reward=1.0, is_valid=True)

        agent_instance.run_trajectory = AsyncMock(side_effect=blocking_run)
        tasks = [asyncio.create_task(af._execute_multi_turn(t, 0)) for t in (traj, traj2)]
        for _ in range(10):
            await asyncio.sleep(0)
        entered = af.ds_agent_classes[0].call_count
        release.set()
        rewards = await asyncio.gather(*tasks)
        assert [r.final_reward for r in rewards] == [1.0, 1.0]
        assert af.ds_agent_classes[0].call_count == 2
        return entered

    @pytest.mark.asyncio
    async def test_max_concurrency_bounds_concurrent_attempts(self):
        af, traj = self._setup()
        af._ds_sandbox_sems[0] = asyncio.Semaphore(1)
        assert await self._run_two_blocking_attempts(af, traj) == 1

    def _stub_pool(self, af, result):
        """Replace the worker pool with a stub recording the request it received."""
        from coda.agentflow.agent_worker import AttemptRequest

        requests = []

        async def run_attempt(request: AttemptRequest):
            requests.append(request)
            return result

        af.agent_worker_pool = SimpleNamespace(run_attempt=run_attempt)
        af.ds_agent_classes[0] = MagicMock(side_effect=AssertionError("agent built in driver"))
        return requests

    @pytest.mark.asyncio
    async def test_worker_pool_result_is_used_without_building_agent(self):
        from coda.agentflow.agent_worker import AttemptResult

        af, traj = self._setup()
        completed = traj.model_copy(deep=True)
        completed.rollout_log_probs = [-0.1]
        completed.segments = [Segment(trainable=True)]
        af.trajectory_store.add(traj.trajectory_id, completed)
        reward = Reward(final_reward=1.0, is_valid=True)
        requests = self._stub_pool(af, AttemptResult(reward=reward, sandbox_id="sandbox-9"))

        assert await af._execute_multi_turn(traj, 0) is reward
        assert len(requests) == 1
        assert requests[0].agent_kwargs["router_url"].endswith(f"/{traj.trajectory_id}/0")
        assert requests[0].payload["prompt"] == traj.prompt
        # The worker's sandbox id is what gets released by the driver.
        af.ds_sandbox_clients[0].delete.assert_called_once_with("sandbox-9")

    @pytest.mark.asyncio
    async def test_worker_error_is_reraised_as_runtime_error(self):
        from coda.agentflow.agent_worker import AttemptResult

        af, traj = self._setup()
        self._stub_pool(af, AttemptResult(error="ValueError: boom"))

        with pytest.raises(RuntimeError, match="ValueError: boom"):
            await af._execute_multi_turn(traj, 0)

    @pytest.mark.asyncio
    async def test_worker_and_in_process_agents_get_the_same_per_attempt_kwargs(self):
        """Both paths build the agent from one dict, so a new constructor argument the
        driver adds reaches agents built in a worker too."""
        from coda.agentflow.agent_worker import AttemptResult

        af, traj = self._setup()
        self._agent_completing(af, traj, Reward(final_reward=1.0, is_valid=True))
        await af._execute_multi_turn(traj, 0)
        in_process = af.ds_agent_classes[0].call_args.kwargs

        requests = self._stub_pool(af, AttemptResult(reward=Reward(final_reward=1.0, is_valid=True)))
        await af._execute_multi_turn(traj, 0)

        # Everything the driver passes in-process, except what the worker rebuilds itself.
        worker_built = {"reward_fn", "sandbox_client", "sandbox_id", *af.ds_configs[0].agent}
        per_attempt = {k: v for k, v in in_process.items() if k not in worker_built}
        assert requests[0].agent_kwargs == per_attempt

    @pytest.mark.asyncio
    async def test_worker_pool_error_is_raised_for_retry(self):
        from coda.agentflow.agent_worker import AttemptResult

        af, traj = self._setup()
        af.trajectory_store.add(traj.trajectory_id, traj)
        self._stub_pool(af, AttemptResult(sandbox_id="sandbox-9", error="ValueError: boom"))

        with pytest.raises(RuntimeError, match="boom"):
            await af._execute_multi_turn(traj, 0)
        af.ds_sandbox_clients[0].delete.assert_called_once_with("sandbox-9")

    @pytest.mark.asyncio
    async def test_no_max_concurrency_is_unbounded(self):
        af, traj = self._setup()
        assert 0 not in af._ds_sandbox_sems
        assert await self._run_two_blocking_attempts(af, traj) == 2

    @pytest.mark.asyncio
    async def test_max_concurrency_slot_released_on_cancel(self):
        af, traj = self._setup()
        af._ds_sandbox_sems[0] = asyncio.Semaphore(1)
        agent_instance = self._agent_completing(af, traj, Reward(final_reward=1.0))

        async def hang(_payload):
            await asyncio.Event().wait()

        agent_instance.run_trajectory = AsyncMock(side_effect=hang)
        task = asyncio.create_task(af._execute_multi_turn(traj, 0))
        for _ in range(10):
            await asyncio.sleep(0)
        assert af._ds_sandbox_sems[0].locked()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not af._ds_sandbox_sems[0].locked()

    @pytest.mark.parametrize("sandbox_cfg, client, expected", [
        ({"type": "k8s", "max_concurrency": 3}, MagicMock(), 3),
        ({"type": "k8s", "max_concurrency": 0}, MagicMock(), None),
        ({"type": "none", "max_concurrency": 3}, None, None),
    ])
    def test_init_builds_sandbox_semaphore_from_config(self, sandbox_cfg, client, expected):
        af = AgentFlow.__new__(AgentFlow)
        af.config = MagicMock()
        af.config.data_sources = [OmegaConf.create({
            "agent": {"name": "dummy_agent"}, "reward": {}, "sandbox": sandbox_cfg,
        })]
        af.ds_configs, af.ds_sandbox_clients, af._ds_sandbox_sems = {}, {}, {}
        af.ds_agent_classes, af.ds_reward_fns = {}, {}
        with (
            patch("coda.agentflow.agent_worker.create_sandbox_client", return_value=client) as create,
            patch("coda.agentflow.agent_worker.get_agent_class", return_value=MagicMock()),
            patch("coda.agentflow.agent_worker.create_reward_fn", return_value=None),
        ):
            af._init_per_datasource()
        sem = af._ds_sandbox_sems.get(0)
        assert (sem._value if sem else None) == expected
        # max_concurrency is an AgentFlow option and must not reach the backend factory.
        passed = create.call_args.args[0]
        assert "max_concurrency" not in passed
        assert passed["type"] == sandbox_cfg["type"]

    @pytest.mark.asyncio
    async def test_creates_new_sandbox_and_injects_client_and_id(self):
        af, traj = self._setup()
        expected = Reward(final_reward=1.0, is_valid=True)
        self._agent_completing(af, traj, expected)
        client = af.ds_sandbox_clients[0]

        reward = await af._execute_multi_turn(traj, 0)

        client.create.assert_not_called()
        client.delete.assert_not_called()
        kwargs = af.ds_agent_classes[0].call_args.kwargs
        assert kwargs["sandbox_client"] is client
        assert kwargs["sandbox_id"] is None
        assert "completion_params" not in kwargs
        assert traj.trajectory_id not in af._sandbox_ids
        assert reward.final_reward == 1.0

    @pytest.mark.asyncio
    async def test_none_sandbox_configuration_makes_no_backend_calls(self):
        af, traj = self._setup()
        client = af.ds_sandbox_clients[0]
        af.ds_sandbox_clients[0] = None
        self._agent_completing(af, traj, Reward(final_reward=1.0))

        await af._execute_multi_turn(traj, 0)

        kwargs = af.ds_agent_classes[0].call_args.kwargs
        assert kwargs["sandbox_client"] is None
        assert kwargs["sandbox_id"] is None
        client.create.assert_not_called()
        client.execute.assert_not_called()
        client.delete.assert_not_called()
        assert af._sandbox_ids == {}

    @pytest.mark.asyncio
    async def test_prepares_sandbox_and_passes_reward_metadata(self):
        af, traj = self._setup()
        reward_fn = MagicMock()
        reward_fn.prepare_sandbox.return_value = {"asset_digest": "a" * 64}
        af.ds_reward_fns[0] = reward_fn
        agent = self._agent_completing(af, traj, Reward(final_reward=1.0))
        client = af.ds_sandbox_clients[0]

        await af._execute_multi_turn(traj, 0)

        reward_fn.prepare_sandbox.assert_called_once_with(
            client,
            "sandbox-1",
            metadata={"docker_image": "example/image:latest"},
        )
        assert af.ds_agent_classes[0].call_args.kwargs["sandbox_id"] == "sandbox-1"
        passed_metadata = agent.run_trajectory.call_args.args[0]["metadata"]
        assert passed_metadata["asset_digest"] == "a" * 64

    @pytest.mark.asyncio
    async def test_partial_resume_reuses_sandbox_state(self):
        af, traj = self._setup()
        reward_fn = MagicMock()
        af.ds_reward_fns[0] = reward_fn
        client = af.ds_sandbox_clients[0]
        digest = {"asset_digest": "trusted"}
        af._sandbox_ids[traj.trajectory_id] = "sandbox-existing"
        af._sandbox_contexts[traj.trajectory_id] = digest
        agent = self._agent_completing(af, traj, Reward(final_reward=1.0))

        await af._execute_multi_turn(traj, 0)

        reward_fn.prepare_sandbox.assert_not_called()
        client.create.assert_not_called()
        passed = agent.run_trajectory.call_args.args[0]
        assert passed["metadata"]["asset_digest"] == "trusted"
        assert passed["resume"] is True

    @pytest.mark.asyncio
    async def test_partial_resume_passes_history_and_initial_prompt(self):
        """Resume hands agents the active-segment history plus the original dataset prompt."""
        af, traj = self._setup()
        traj.prompt = [{"role": "user", "content": "fix the bug"}]
        history = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "fix the bug"},
            {"role": "assistant", "content": "", "tool_calls": []},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        ]
        traj.chat_completions = {0: history}
        agent = self._agent_completing(af, traj, Reward(final_reward=1.0))

        await af._execute_multi_turn(traj, 0)

        passed = agent.run_trajectory.call_args.args[0]
        assert passed["prompt"] == history
        assert passed["initial_prompt"] == [{"role": "user", "content": "fix the bug"}]
        # History alone (e.g. a retry whose sandbox was released) is not a resume.
        assert passed["resume"] is False

    @pytest.mark.asyncio
    async def test_reuses_pooled_sandbox_id_without_creating(self):
        af, traj = self._setup()
        self._agent_completing(af, traj, Reward(final_reward=1.0))
        client = af.ds_sandbox_clients[0]
        af._sandbox_ids[traj.trajectory_id] = "sandbox-existing"

        await af._execute_multi_turn(traj, 0)

        client.create.assert_not_called()
        assert af.ds_agent_classes[0].call_args.kwargs["sandbox_id"] == "sandbox-existing"
        client.delete.assert_called_once_with("sandbox-existing")

    @pytest.mark.asyncio
    async def test_releases_sandbox_on_failure(self):
        """A raised exception (e.g. missing rollout_log_probs) must still release the sandbox."""
        af, traj = self._setup()
        client = af.ds_sandbox_clients[0]
        client.create.return_value = "sandbox-1"

        def build_agent(**kwargs):
            agent = MagicMock()
            agent.run_trajectory = AsyncMock(return_value=Reward(final_reward=1.0))
            agent.close = AsyncMock()
            agent.sandbox_id = "sandbox-1"
            client.create(image="example/image:latest")
            return agent

        af.ds_agent_classes[0] = MagicMock(side_effect=build_agent)
        completed = traj.model_copy(deep=True)
        af.trajectory_store.add(traj.trajectory_id, completed)

        with pytest.raises(RuntimeError, match="without rollout log probs"):
            await af._execute_multi_turn(traj, 0)

        client.delete.assert_called_once_with("sandbox-1")
        assert traj.trajectory_id not in af._sandbox_ids

    @pytest.mark.asyncio
    async def test_keeps_sandbox_on_cancel_when_partial_rollout_enabled(self):
        """CancelledError with partial_rollout_enabled=True must keep the sandbox pooled."""
        af, traj = self._setup(partial_rollout_enabled=True)
        client = af.ds_sandbox_clients[0]
        af._sandbox_ids[traj.trajectory_id] = "sandbox-existing"

        agent_instance = MagicMock()
        agent_instance.run_trajectory = AsyncMock(side_effect=asyncio.CancelledError())
        agent_instance.close = AsyncMock()
        agent_instance.sandbox_id = "sandbox-existing"
        af.ds_agent_classes[0] = MagicMock(return_value=agent_instance)

        with pytest.raises(asyncio.CancelledError):
            await af._execute_multi_turn(traj, 0)

        client.delete.assert_not_called()
        assert af._sandbox_ids[traj.trajectory_id] == "sandbox-existing"
        agent_instance.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_releases_sandbox_on_cancel_when_partial_rollout_disabled(self):
        """CancelledError with partial_rollout_enabled=False must still release the sandbox."""
        af, traj = self._setup(partial_rollout_enabled=False)
        client = af.ds_sandbox_clients[0]
        af.trajectory_store.add(traj.trajectory_id, traj)
        af._sandbox_ids[traj.trajectory_id] = "sandbox-existing"

        agent_instance = MagicMock()
        agent_instance.run_trajectory = AsyncMock(side_effect=asyncio.CancelledError())
        agent_instance.close = AsyncMock()
        agent_instance.sandbox_id = "sandbox-existing"
        af.ds_agent_classes[0] = MagicMock(return_value=agent_instance)

        with pytest.raises(asyncio.CancelledError):
            await af._execute_multi_turn(traj, 0)

        client.delete.assert_called_once_with("sandbox-existing")
        assert traj.trajectory_id not in af._sandbox_ids

    @pytest.mark.asyncio
    async def test_missing_attempt_in_store_raises(self):
        """If the agent completes but the store has no matching attempt, raise RuntimeError."""
        af, traj = self._setup()
        agent_instance = MagicMock()
        agent_instance.run_trajectory = AsyncMock(return_value=Reward(final_reward=1.0))
        agent_instance.close = AsyncMock()
        af.ds_agent_classes[0] = MagicMock(return_value=agent_instance)

        with pytest.raises(RuntimeError, match="missing from trajectory store"):
            await af._execute_multi_turn(traj, 0)

    @pytest.mark.asyncio
    async def test_no_trainable_segment_raises(self):
        """A completed attempt whose segments are all non-trainable must raise RuntimeError."""
        af, traj = self._setup()
        completed = traj.model_copy(deep=True)
        completed.rollout_log_probs = [-0.1]
        completed.segments = [Segment(trainable=False)]
        af.trajectory_store.add(traj.trajectory_id, completed)

        agent_instance = MagicMock()
        agent_instance.run_trajectory = AsyncMock(return_value=Reward(final_reward=1.0))
        agent_instance.close = AsyncMock()
        af.ds_agent_classes[0] = MagicMock(return_value=agent_instance)

        with pytest.raises(RuntimeError, match="without trainable Segment"):
            await af._execute_multi_turn(traj, 0)

    @pytest.mark.asyncio
    async def test_constructor_failure_releases_pooled_sandbox(self):
        af, traj = self._setup()
        client = af.ds_sandbox_clients[0]
        af.trajectory_store.add(traj.trajectory_id, traj)
        af._sandbox_ids[traj.trajectory_id] = "sandbox-existing"
        af.ds_agent_classes[0] = MagicMock(side_effect=ValueError("constructor failed"))

        with pytest.raises(ValueError, match="constructor failed"):
            await af._execute_multi_turn(traj, 0)

        client.delete.assert_called_once_with("sandbox-existing")
        assert traj.trajectory_id not in af._sandbox_ids

    @pytest.mark.asyncio
    async def test_agent_close_called_even_on_exception(self):
        """agent.close() must run in the finally block regardless of outcome."""
        af, traj = self._setup()
        agent_instance = MagicMock()
        agent_instance.run_trajectory = AsyncMock(side_effect=ValueError("boom"))
        agent_instance.close = AsyncMock()
        af.ds_agent_classes[0] = MagicMock(return_value=agent_instance)

        with pytest.raises(ValueError, match="boom"):
            await af._execute_multi_turn(traj, 0)

        agent_instance.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_agent_close_failure_keeps_reward_and_releases_sandbox(self, caplog):
        af, traj = self._setup()
        agent_instance = self._agent_completing(af, traj, Reward(final_reward=1.0))
        agent_instance.close = AsyncMock(side_effect=RuntimeError("close failed"))
        client = af.ds_sandbox_clients[0]
        af._sandbox_ids[traj.trajectory_id] = "sandbox-existing"

        reward = await af._execute_multi_turn(traj, 0)

        assert reward.final_reward == 1.0
        assert "close failed" in caplog.text
        client.delete.assert_called_once_with("sandbox-existing")
        assert traj.trajectory_id not in af._sandbox_ids


# ---------------------------------------------------------------------------
# _release_sandbox()
# ---------------------------------------------------------------------------

class TestReleaseSandbox:
    def _setup(self):
        """An AgentFlow whose t1 trajectory has a pooled sandbox on ds 0."""
        af = _make_agent_flow()
        client = MagicMock()
        af.ds_sandbox_clients[0] = client
        af.trajectory_store.add("t1", _make_trajectory("t1"))
        af._sandbox_ids["t1"] = "sandbox-1"
        af._sandbox_ds_indices["t1"] = 0
        return af, client

    @pytest.mark.asyncio
    async def test_noop_when_no_pooled_sandbox(self):
        af = _make_agent_flow()
        assert "unknown-traj" not in af._sandbox_ids

    @pytest.mark.asyncio
    async def test_deletes_and_drops_from_pool(self):
        af, client = self._setup()

        await af._release_sandbox("t1")

        client.delete.assert_called_once_with("sandbox-1")
        assert "t1" not in af._sandbox_ids

    @pytest.mark.asyncio
    async def test_pool_is_dropped_before_delete(self):
        af, client = self._setup()

        def assert_cleared(_sandbox_id):
            assert "t1" not in af._sandbox_ids

        client.delete.side_effect = assert_cleared
        await af._release_sandbox("t1")

    @pytest.mark.asyncio
    async def test_delete_exception_is_logged_not_raised(self, caplog):
        import logging

        af, client = self._setup()
        client.delete.side_effect = Exception("delete failed")

        with caplog.at_level(logging.WARNING, logger="coda.agentflow.agent_flow"):
            await af._release_sandbox("t1")

        assert "t1" not in af._sandbox_ids
        assert any("delete failed" in r.getMessage() for r in caplog.records)

    @pytest.mark.asyncio
    async def test_releases_sandbox_when_trajectory_already_removed_from_store(self):
        """clear() / _release_sandbox() must not KeyError after _emit_terminal_trajectory deletes from store."""
        af = _make_agent_flow()
        client = MagicMock()
        af.ds_sandbox_clients[0] = client
        af._sandbox_ids["t1"] = "sandbox-1"
        af._sandbox_ds_indices["t1"] = 0
        # Trajectory is intentionally absent from af.trajectory_store (already emitted).

        with patch.object(af._resources, "aclose", new_callable=AsyncMock):
            await af.clear()

        client.delete.assert_called_once_with("sandbox-1")
        assert "t1" not in af._sandbox_ids
        assert "t1" not in af._sandbox_ds_indices


class TestExecuteSingleTurn:
    """completion_params from data-source config must be merged into the POST body."""

    def _setup(self, completion_params=None):
        af = _make_agent_flow()
        # completion_params live per data source; construct a fresh DictConfig so
        # OmegaConf can spread it via ** when the impl builds the JSON body.
        ds = OmegaConf.create({
            "agent": {"name": ""},
            "reward": {},
            "sandbox": {"type": "none", "max_concurrency": 0},
            "max_response_len_per_trajectory": 512,
            "completion_params": completion_params if completion_params is not None else {},
        })
        af.ds_configs[0] = ds
        # Stub reward_fn so _execute_single_turn returns quickly
        af.ds_reward_fns[0] = MagicMock(return_value=Reward(final_reward=1.0, is_valid=True))
        # Stub trajectory store lookup
        traj = _make_trajectory("t1")
        af.trajectory_store.add(traj.trajectory_id, traj)
        return af, traj

    @pytest.mark.asyncio
    async def test_default_no_completion_params(self):
        """With empty completion_params the body contains only the standard fields."""
        af, traj = self._setup(completion_params={})
        mock_resp = MagicMock()
        mock_resp.raise_for_status = MagicMock()
        with _patch_generation_client(af) as client:
            client.post = AsyncMock(return_value=mock_resp)
            await af._execute_single_turn(traj, 0)
            body = client.post.call_args.kwargs["json"]
        assert set(body.keys()) == {"model", "messages", "max_tokens"}
        assert body["max_tokens"] == 512

    @pytest.mark.asyncio
    async def test_completion_params_not_forwarded(self):
        """Router reads sampling params from data-source config directly."""
        af, traj = self._setup(completion_params={"top_p": 0.9, "top_k": 50})
        mock_resp = MagicMock()
        mock_resp.raise_for_status = MagicMock()
        with _patch_generation_client(af) as client:
            client.post = AsyncMock(return_value=mock_resp)
            await af._execute_single_turn(traj, 0)
            body = client.post.call_args.kwargs["json"]
        assert set(body) == {"model", "messages", "max_tokens"}

    @pytest.mark.asyncio
    async def test_context_length_exceeded_uses_partial_response_for_reward(self):
        af = AgentFlow.__new__(AgentFlow)
        af.router_url = "http://router"
        af._active_tasks = set()
        af._generate_sem = asyncio.Semaphore(1)
        af.trajectory_store = TrajectoryStore()
        ds_cfg = MagicMock()
        ds_cfg.max_response_len_per_trajectory = 128
        ds_cfg.completion_params = {}
        af.ds_configs = {0: ds_cfg}
        reward_fn = MagicMock(return_value=Reward(final_reward=0.25, is_valid=True))
        af.ds_reward_fns = {0: reward_fn}
        af.config = MagicMock()
        af.config.trainer.temperature = 1.0
        af.config.agentflow.router.proxy_timeout_seconds = 30

        traj = _make_trajectory("t-overlong", TrajectoryStatus.GENERATING)
        partial = traj.model_copy(deep=True)
        partial.chat_completions = {0: [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "partial"},
        ]}
        af.trajectory_store.add(traj.trajectory_id, partial)
        response = httpx.Response(
            status_code=400,
            json={"error": {"type": CONTEXT_LENGTH_EXCEEDED, "message": "exhausted"}},
            request=httpx.Request("POST", "http://router/t-overlong/0/v1/chat/completions"),
        )
        with _patch_generation_client(af) as client:
            client.post = AsyncMock(return_value=response)
            reward = await af._execute_single_turn(traj, 0)

        assert reward.final_reward == 0.25
        reward_fn.assert_called_once()
        assert reward_fn.call_args.args[0][-1]["content"] == "partial"

    @pytest.mark.asyncio
    async def test_execute_single_turn_uses_active_segment_not_last_chat(self):
        """messages must come from active_segment_id's chat, even if it isn't chat_completions[-1].

        Simulates a trajectory that forked a subagent branch (appended a later chat_completions
        entry for the child) while active_segment_id remained on the parent/mainline segment.
        """
        af, traj = self._setup()
        traj.active_segment_id = 0
        traj.chat_completions = {
            0: [{"role": "user", "content": "mainline"}],
            1: [{"role": "user", "content": "subagent branch, must not be used"}],
        }
        mock_resp = MagicMock()
        mock_resp.raise_for_status = MagicMock()
        with _patch_generation_client(af) as client:
            client.post = AsyncMock(return_value=mock_resp)
            await af._execute_single_turn(traj, 0)
            body = client.post.call_args.kwargs["json"]

        assert body["messages"] == [{"role": "user", "content": "mainline"}]


# ---------------------------------------------------------------------------
# check_keepalive_config
# ---------------------------------------------------------------------------

def _keepalive_config(agent_server=30, agent_client=10, rollout_client=10, sglang="30"):
    return OmegaConf.create({
        "agentflow": {"router": {
            "agent_server_keepalive_seconds": agent_server,
            "agent_client_keepalive_seconds": agent_client,
            "rollout_client_keepalive_seconds": rollout_client,
        }},
        "rollout": {"env_vars": {"SGLANG_TIMEOUT_KEEP_ALIVE": sglang}},
    })


def test_keepalive_defaults_pass():
    check_keepalive_config(OmegaConf.load(
        os.path.join(os.path.dirname(__file__), "../../../conf/default.yaml")))


@pytest.mark.parametrize("kwargs, key", [
    ({"agent_server": 15}, "agent_client_keepalive_seconds"),  # agent -> router margin 5s
    ({"agent_client": 30}, "agent_client_keepalive_seconds"),  # client not below server
    ({"sglang": "15"}, "rollout_client_keepalive_seconds"),  # router -> SGLang margin 5s
])
def test_keepalive_margin_too_small_rejected(kwargs, key):
    with pytest.raises(ValueError, match=key):
        check_keepalive_config(_keepalive_config(**kwargs))


# ---------------------------------------------------------------------------
# delete_all_sandboxes (exit-time cleanup)
# ---------------------------------------------------------------------------

def test_delete_all_sandboxes_covers_every_data_source_client():
    clients = {0: MagicMock(), 1: None, 2: MagicMock()}

    with patch("coda.agentflow.agent_flow.close_and_delete_all") as cleanup:
        AgentFlow.delete_all_sandboxes(
            MagicMock(
                ds_sandbox_clients=clients, agent_worker_pool=None, _sandboxes_deleted=False
            ),
            timeout_seconds=7,
        )

    cleanup.assert_called_once_with([clients[0], clients[2]], 7)


def test_delete_all_sandboxes_kills_workers_before_sweeping():
    """A live worker could otherwise create a sandbox after the label-scoped sweep."""
    from types import SimpleNamespace

    order = []
    pool = MagicMock()
    pool.shutdown.side_effect = lambda: order.append("workers")
    flow = SimpleNamespace(
        ds_sandbox_clients={0: MagicMock()}, agent_worker_pool=pool, _sandboxes_deleted=False
    )

    with patch(
        "coda.agentflow.agent_flow.close_and_delete_all",
        side_effect=lambda clients, timeout: order.append("driver"),
    ):
        AgentFlow.delete_all_sandboxes(flow, timeout_seconds=5)

    assert order == ["workers", "driver"]


def test_delete_all_sandboxes_runs_only_once():
    """The signal handler and main()'s finally both call it; the sweep must not repeat."""
    from types import SimpleNamespace

    pool = MagicMock()
    flow = SimpleNamespace(
        ds_sandbox_clients={0: MagicMock()}, agent_worker_pool=pool, _sandboxes_deleted=False
    )

    with patch("coda.agentflow.agent_flow.close_and_delete_all") as cleanup:
        AgentFlow.delete_all_sandboxes(flow, timeout_seconds=5)
        AgentFlow.delete_all_sandboxes(flow, timeout_seconds=5)

    cleanup.assert_called_once()
    pool.shutdown.assert_called_once()
