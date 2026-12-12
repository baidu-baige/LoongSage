"""Unit tests for out-of-process agent execution."""

import asyncio

import pytest

ray = pytest.importorskip("ray")

from coda.agentflow.agent_worker import (  # noqa: E402
    AgentWorker,
    AttemptRequest,
    AttemptResult,
    DataSourceContext,
    forwarded_env_vars,
)
from coda.reward.reward import Reward  # noqa: E402


class _FakeAgent:
    """Minimal agent: records what it was given and whether it was closed."""

    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.sandbox_id = kwargs.get("sandbox_id")
        self.closed = False
        self.cancelled = False
        _FakeAgent.instances.append(self)

    async def run_trajectory(self, payload):
        self.payload = payload
        return Reward(final_reward=1.0)

    async def close(self):
        self.closed = True


class _CreatingAgent(_FakeAgent):
    """Agent that creates its own sandbox, as agents without prepare_sandbox do."""

    async def run_trajectory(self, payload):
        self.sandbox_id = "sandbox-made-by-agent"
        return Reward(final_reward=0.5)


class _FailingAgent(_FakeAgent):
    async def run_trajectory(self, payload):
        raise ValueError("boom")


class _HangingAgent(_FakeAgent):
    async def run_trajectory(self, payload):
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            self.cancelled = True
            raise


def _worker(agent_cls) -> AgentWorker:
    worker = AgentWorker(ds_configs={0: {}}, max_concurrency=4, run_id="driver-run-id")
    worker._contexts[0] = DataSourceContext(
        agent_class=agent_cls, reward_fn=object(), sandbox_client=None, agent_cfg={},
    )
    return worker


def _request(sandbox_id="sandbox-from-driver") -> AttemptRequest:
    return AttemptRequest(
        ds_index=0, trajectory_id="traj0", attempt_id=0, payload={"prompt": []},
        agent_kwargs={"router_url": "http://127.0.0.1:1/traj0/0", "max_response_len_per_trajectory": 128},
        sandbox_id=sandbox_id,
    )


@pytest.fixture(autouse=True)
def _clear_instances():
    _FakeAgent.instances.clear()
    yield


def test_run_attempt_returns_reward_and_closes_agent():
    result = asyncio.run(_worker(_FakeAgent).run_attempt(_request()))
    assert isinstance(result, AttemptResult)
    assert result.error is None
    assert result.reward.final_reward == 1.0
    assert result.sandbox_id == "sandbox-from-driver"
    agent = _FakeAgent.instances[0]
    assert agent.closed
    assert agent.kwargs["router_url"] == "http://127.0.0.1:1/traj0/0"
    assert agent.payload == {"prompt": []}


def test_sandbox_created_by_agent_is_reported_back():
    result = asyncio.run(_worker(_CreatingAgent).run_attempt(_request(sandbox_id=None)))
    assert result.sandbox_id == "sandbox-made-by-agent"


def test_failure_becomes_error_string_not_exception():
    result = asyncio.run(_worker(_FailingAgent).run_attempt(_request()))
    assert result.reward is None
    assert result.error.startswith("ValueError: boom")
    assert "Traceback" in result.error
    assert _FakeAgent.instances[0].closed


def test_cancel_runs_agent_cleanup_then_propagates():
    async def scenario():
        worker = _worker(_HangingAgent)
        task = asyncio.ensure_future(worker.run_attempt(_request()))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    agent = _FakeAgent.instances[0]
    assert agent.cancelled
    assert agent.closed


class _CreatingThenHangingAgent(_HangingAgent):
    async def run_trajectory(self, payload):
        self.sandbox_id = "sandbox-made-by-agent"
        return await super().run_trajectory(payload)


class _RecordingSandboxClient:
    def __init__(self):
        self.deleted = []

    def delete(self, sandbox_id):
        self.deleted.append(sandbox_id)


def _cancel_attempt(agent_cls, request):
    client = _RecordingSandboxClient()

    async def scenario():
        worker = _worker(agent_cls)
        worker._contexts[0].sandbox_client = client
        task = asyncio.ensure_future(worker.run_attempt(request))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    return client


def test_cancel_deletes_sandbox_the_agent_created():
    """PR #51: the driver never learns this id, so the worker must delete it."""
    client = _cancel_attempt(_CreatingThenHangingAgent, _request(sandbox_id=None))
    assert client.deleted == ["sandbox-made-by-agent"]
    assert _FakeAgent.instances[0].closed


def test_cancel_leaves_driver_sandbox_to_the_driver():
    client = _cancel_attempt(_HangingAgent, _request(sandbox_id="sandbox-from-driver"))
    assert client.deleted == []


@pytest.mark.parametrize("agent_cls", [_CreatingAgent, _FailingAgent])
def test_close_failure_preserves_attempt_result(agent_cls, caplog):
    class _CloseFailingAgent(agent_cls):
        async def close(self):
            await super().close()
            raise RuntimeError("close failed")

    result = asyncio.run(_worker(_CloseFailingAgent).run_attempt(_request(sandbox_id=None)))

    assert _FakeAgent.instances[0].closed
    assert "close failed" in caplog.text
    if agent_cls is _CreatingAgent:
        assert result.error is None
        assert result.reward.final_reward == 0.5
        assert result.sandbox_id == "sandbox-made-by-agent"
    else:
        assert result.error.startswith("ValueError: boom")
        assert "Traceback" in result.error
        assert result.reward is None


def test_close_failure_preserves_cancellation_and_sandbox_cleanup(caplog):
    class _CloseFailingAgent(_CreatingThenHangingAgent):
        async def close(self):
            await super().close()
            raise RuntimeError("close failed")

    client = _cancel_attempt(_CloseFailingAgent, _request(sandbox_id=None))

    assert client.deleted == ["sandbox-made-by-agent"]
    assert _FakeAgent.instances[0].cancelled
    assert _FakeAgent.instances[0].closed
    assert "close failed" in caplog.text


def test_cancellation_during_close_propagates():
    class _CloseCancelledAgent(_FakeAgent):
        async def close(self):
            await super().close()
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(_worker(_CloseCancelledAgent).run_attempt(_request()))
    assert _FakeAgent.instances[0].closed


class _FakeRef:
    """Awaitable standing in for a Ray ObjectRef; resolves when the test says so."""

    def __init__(self):
        self.done = asyncio.Event()
        self.error = None
        self.awaits = 0

    def __await__(self):
        self.awaits += 1
        yield from self.done.wait().__await__()
        if self.error is not None:
            raise self.error
        return AttemptResult(sandbox_id="sandbox-from-driver")

    def resolve(self):
        self.done.set()


class _WorkerHandle:
    """Fake actor handle: records the refs it hands back."""

    def __init__(self):
        self.refs = []
        self.run_attempt = self

    def remote(self, request):
        ref = _FakeRef()
        self.refs.append(ref)
        return ref


def _bare_pool(num_workers):
    """An AgentWorkerPool with fake workers, bypassing Ray actor creation."""
    from coda.agentflow.agent_worker import AgentWorkerPool

    pool = AgentWorkerPool.__new__(AgentWorkerPool)
    pool._num_workers = num_workers
    pool._workers = [_WorkerHandle() for _ in range(num_workers)]
    pool._inflight = [0] * num_workers
    return pool


def test_dispatch_prefers_the_worker_with_fewest_attempts():
    async def scenario():
        pool = _bare_pool(3)
        workers = pool._workers
        tasks = [asyncio.ensure_future(pool.run_attempt(_request())) for _ in range(3)]
        await asyncio.sleep(0)
        assert [len(w.refs) for w in workers] == [1, 1, 1]

        workers[1].refs[0].resolve()
        await tasks[1]

        # Round-robin would hand the fourth attempt to worker 0 again.
        fourth = asyncio.ensure_future(pool.run_attempt(_request()))
        await asyncio.sleep(0)
        assert [len(w.refs) for w in workers] == [1, 2, 1]

        for worker in workers:
            for ref in worker.refs:
                ref.resolve()
        await asyncio.gather(*tasks, fourth)

    asyncio.run(scenario())


def test_inflight_count_is_released_on_success_and_failure():
    async def scenario():
        pool = _bare_pool(1)
        worker = pool._workers[0]

        ok = asyncio.ensure_future(pool.run_attempt(_request()))
        await asyncio.sleep(0)
        worker.refs[0].resolve()
        await ok
        assert pool._inflight == [0]

        bad = asyncio.ensure_future(pool.run_attempt(_request()))
        await asyncio.sleep(0)
        worker.refs[1].error = ValueError("boom")
        worker.refs[1].resolve()
        with pytest.raises(ValueError, match="boom"):
            await bad
        assert pool._inflight == [0]

    asyncio.run(scenario())


def test_cancel_does_not_wait_when_driver_owns_sandbox(monkeypatch):
    monkeypatch.setattr(ray, "cancel", lambda ref: None)

    async def scenario():
        pool = _bare_pool(1)
        request = _request(sandbox_id="sandbox-from-driver")
        task = asyncio.ensure_future(pool.run_attempt(request))
        await asyncio.sleep(0)
        task.cancel()
        pool._workers[0].refs[0].resolve()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert pool._workers[0].refs[0].awaits == 1  # no cleanup wait
        assert pool._inflight == [0]

    asyncio.run(scenario())


def test_cancel_waits_for_worker_owned_sandbox_cleanup(monkeypatch):
    monkeypatch.setattr(ray, "cancel", lambda ref: None)

    async def scenario():
        pool = _bare_pool(1)
        task = asyncio.ensure_future(pool.run_attempt(_request(sandbox_id=None)))
        await asyncio.sleep(0)
        task.cancel()
        pool._workers[0].refs[0].resolve()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert pool._workers[0].refs[0].awaits == 2  # waited for cleanup
        assert pool._inflight == [0]

    asyncio.run(scenario())


def test_worker_builds_sandbox_clients_with_the_driver_run_id(monkeypatch):
    from types import SimpleNamespace

    from coda.agentflow import agent_worker as mod

    seen = {}
    monkeypatch.setattr(mod, "get_agent_class", lambda name: object)
    monkeypatch.setattr(mod, "create_reward_fn", lambda cfg: object())
    monkeypatch.setattr(mod, "create_sandbox_client", lambda cfg: seen.update(cfg) or None)
    ds_cfg = SimpleNamespace(
        agent={"name": "mini-swe"},
        sandbox={"type": "k8s", "max_concurrency": 8},
        reward={},
    )

    AgentWorker({0: ds_cfg}, max_concurrency=4, run_id="driver-run-id")._context(0)

    assert seen == {"type": "k8s", "run_id": "driver-run-id"}


def test_worker_loads_custom_extensions(monkeypatch):
    """Registries are per-process, so the actor must import coda/custom itself.

    Hiding the module is what makes this a regression test: registration is
    process-global, so once anything in the test session has imported
    coda/custom, the names stay resolvable whether or not the worker loads them.
    """
    import sys

    from coda.agentflow.agent import get_agent_class
    from coda.reward import get_reward_class

    monkeypatch.delitem(sys.modules, "coda.custom", raising=False)

    AgentWorker(ds_configs={}, max_concurrency=1, run_id="driver-run-id")

    assert "coda.custom" in sys.modules
    assert get_agent_class("countdown") is not None
    assert get_reward_class("countdown") is not None


def test_dead_worker_is_replaced_only_once(caplog):
    """All attempts in flight on a dead actor see RayActorError; one replacement."""
    async def scenario():
        pool = _bare_pool(1)
        dead = pool._workers[0]
        created = []

        def _new_worker():
            created.append(_WorkerHandle())
            return created[-1]

        pool._new_worker = _new_worker
        tasks = [asyncio.ensure_future(pool.run_attempt(_request())) for _ in range(3)]
        await asyncio.sleep(0)
        assert len(dead.refs) == 3
        for ref in dead.refs:
            ref.error = ray.exceptions.RayActorError()
            ref.resolve()

        results = await asyncio.gather(*tasks)
        assert all(r.error.startswith("agent worker died") for r in results)
        assert len(created) == 1
        assert pool._workers[0] is created[0]
        assert pool._inflight == [0]

    asyncio.run(scenario())

    replacement_logs = [
        record for record in caplog.records
        if record.name == "coda.agentflow.agent_worker" and "died, replacing it" in record.getMessage()
    ]
    assert len(replacement_logs) == 1


def test_pool_configures_worker_concurrency_and_run_id(monkeypatch):
    from coda.agentflow import agent_worker as mod

    actor_options = {}
    seen = []

    class _WorkerCls:
        def options(self, **kwargs):
            actor_options.update(kwargs)
            return self

        def remote(self, ds_configs, max_concurrency, run_id):
            seen.append((max_concurrency, run_id))

    monkeypatch.setattr(ray, "remote", lambda cls: _WorkerCls())

    mod.AgentWorkerPool(ds_configs={}, num_workers=2, max_concurrency=4)

    assert actor_options.get("max_concurrency") == 4
    assert seen == [(4, mod.RUN_ID)] * 2


def test_forwarded_env_forwards_only_pythonpath(monkeypatch):
    monkeypatch.setenv("MYSANDBOX_TOKEN", "secret")
    monkeypatch.setenv("UNRELATED_VAR", "x")
    monkeypatch.setenv("PYTHONPATH", "/repo")

    assert forwarded_env_vars() == {"PYTHONPATH": "/repo"}


def test_forwarded_env_omits_missing_pythonpath(monkeypatch):
    monkeypatch.delenv("PYTHONPATH", raising=False)

    assert forwarded_env_vars() == {}


def _flow_stub(partial, prepare_sandbox, agent_name="mini-swe", agentflow_cfg=None, agent_workers=8):
    """Enough of an AgentFlow for _init_agent_worker_pool, without starting a router."""
    import contextlib
    from types import SimpleNamespace

    from omegaconf import OmegaConf

    reward_fn = SimpleNamespace()
    if prepare_sandbox:
        reward_fn.prepare_sandbox = lambda *a, **k: {}
    if agentflow_cfg is None:
        agentflow_cfg = {
            "agent_workers": agent_workers,
            "agent_worker_max_concurrency": 256,
            "router": {"abort_timeout_seconds": 600},
        }
    return SimpleNamespace(
        config=OmegaConf.create({"agentflow": agentflow_cfg}),
        partial_rollout_enabled=partial,
        ds_configs={0: OmegaConf.create({"agent": {"name": agent_name}})},
        ds_sandbox_clients={0: object()},
        ds_reward_fns={0: reward_fn},
        _resources=contextlib.AsyncExitStack(),
    )


def test_pool_is_not_created_when_workers_is_zero():
    from coda.agentflow.agent_flow import AgentFlow

    flow = _flow_stub(agent_workers=0, partial=False, prepare_sandbox=True)
    AgentFlow._init_agent_worker_pool(flow)
    assert flow.agent_worker_pool is None


def test_pool_is_skipped_when_all_sources_are_single_turn():
    from coda.agentflow.agent_flow import AgentFlow

    flow = _flow_stub(agent_workers=8, partial=False, prepare_sandbox=True, agent_name=None)
    AgentFlow._init_agent_worker_pool(flow)
    assert flow.agent_worker_pool is None


def test_pool_uses_default_yaml_values(monkeypatch):
    from pathlib import Path

    from omegaconf import OmegaConf

    from coda.agentflow import agent_flow as agent_flow_mod

    created = {}

    class _RecordingPool:
        def __init__(self, ds_configs, num_workers, max_concurrency):
            created.update(num_workers=num_workers, max_concurrency=max_concurrency)

        def shutdown(self):
            pass

    monkeypatch.setattr(agent_flow_mod, "AgentWorkerPool", _RecordingPool)
    default_yaml = Path(__file__).resolve().parents[3] / "conf" / "default.yaml"
    agentflow_cfg = OmegaConf.to_container(OmegaConf.load(default_yaml).agentflow)
    flow = _flow_stub(partial=False, prepare_sandbox=True, agentflow_cfg=agentflow_cfg)
    agent_flow_mod.AgentFlow._init_agent_worker_pool(flow)
    assert created == {"num_workers": 8, "max_concurrency": 512}


def test_partial_rollout_without_prepare_sandbox_is_rejected():
    from coda.agentflow.agent_flow import AgentFlow

    flow = _flow_stub(agent_workers=8, partial=True, prepare_sandbox=False)
    with pytest.raises(ValueError, match="prepare_sandbox"):
        AgentFlow._init_agent_worker_pool(flow)
