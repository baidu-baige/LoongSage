"""Unit tests for the stateless SandboxClient contract."""

import subprocess
import sys
import threading
import time
from typing import Any
from unittest.mock import MagicMock

import pytest
from omegaconf import OmegaConf

from coda.agentflow.agent.bcp.bcp_agent import BCPAgent
from coda.agentflow.agent.gsm8k.gsm8k_agent import GSM8KAgent
from coda.agentflow.sandbox.base import (
    CommandResult,
    ExecutionCancelled,
    SandboxClient,
    run_interruptible,
)
from coda.reward.functions.r2e_gym import R2EGymReward


class _FakeClient(SandboxClient):
    def __init__(self) -> None:
        self.created_with: list[dict[str, Any]] = []
        self.executed: list[tuple[str, str, dict[str, Any]]] = []
        self.deleted: list[str] = []

    def create(self, **kwargs: Any) -> str:
        self.created_with.append(kwargs)
        return f"sbx-{len(self.created_with)}"

    def execute(
        self, sandbox_id: str, command: str, **kwargs: Any
    ) -> dict[str, Any]:
        self.executed.append((sandbox_id, command, kwargs))
        return {"exit_code": 0, "stdout": sandbox_id, "stderr": ""}

    def delete(self, sandbox_id: str, **kwargs: Any) -> None:
        self.deleted.append(sandbox_id)


def test_one_client_manages_independent_instances() -> None:
    client = _FakeClient()

    first = client.create(image="img:1")
    second = client.create(image="img:2")
    first_result = client.execute(first, "pwd", workdir="/one")
    second_result = client.execute(second, "pwd", workdir="/two")
    client.delete(first)
    client.delete(second)

    assert (first, second) == ("sbx-1", "sbx-2")
    assert first_result["stdout"] == first
    assert second_result["stdout"] == second
    assert client.executed == [
        (first, "pwd", {"workdir": "/one"}),
        (second, "pwd", {"workdir": "/two"}),
    ]
    assert client.deleted == [first, second]
    assert not hasattr(client, "_sandbox_id")


def test_docker_config_uses_standard_command_timeout() -> None:
    from coda.agentflow.sandbox.docker_sandbox import DockerSandboxClient

    client = DockerSandboxClient.from_config({"command_exec_timeout_seconds": 321})

    assert client.timeout == 321


def test_gsm8k_agent_has_no_backend_behavior() -> None:
    client = MagicMock()

    agent = GSM8KAgent(
        router_url="http://router",
        reward_fn=MagicMock(),
        sandbox_client=client,
        sandbox_id="sandbox-1",
    )

    assert not hasattr(agent, "execute")
    client.create.assert_not_called()
    client.execute.assert_not_called()
    client.delete.assert_not_called()


def test_bcp_agent_has_no_backend_behavior() -> None:
    client = MagicMock()

    with pytest.MonkeyPatch.context() as monkeypatch:
        http_client = MagicMock()
        monkeypatch.setattr("coda.agentflow.agent.bcp.bcp_agent.httpx.AsyncClient", http_client)
        agent = BCPAgent(
            router_url="http://router",
            retrieval_service_url="http://retrieval",
            reward_fn=MagicMock(),
            sandbox_client=client,
            sandbox_id="sandbox-1",
        )

    assert not hasattr(agent, "execute")
    assert hasattr(agent, "_execute_tool")
    client.create.assert_not_called()
    client.execute.assert_not_called()
    client.delete.assert_not_called()


def test_r2e_prepare_returns_digest_for_client_and_id() -> None:
    digest = "a" * 64
    client = MagicMock()
    client.execute.return_value = {
        "exit_code": 0,
        "stdout": f"setup complete\nCODA_R2E_ASSET_SHA256={digest}\n",
        "stderr": "",
    }

    result = R2EGymReward(OmegaConf.create({})).prepare_sandbox(
        client, "sandbox-3", metadata={"repo_path": "/workspace"}
    )

    assert result == {"_coda_r2e_asset_sha256": digest}
    args, kwargs = client.execute.call_args
    assert args[0] == "sandbox-3"
    assert "CODA_R2E_ASSET_SHA256" in args[1]
    assert kwargs == {"workdir": "/workspace"}


def _docker_client(timeout_seconds: int = 600):
    from coda.agentflow.sandbox.docker_sandbox import DockerSandboxClient

    return DockerSandboxClient.from_config({"command_exec_timeout_seconds": timeout_seconds})


def _k8s_client(timeout_seconds: int = 600):
    from coda.agentflow.sandbox.k8s_sandbox import K8sSandboxClient

    return K8sSandboxClient.from_config({"command_exec_timeout_seconds": timeout_seconds})


def _completed(returncode: int, stdout: str = "", stderr: str = ""):
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


_CLIENTS = [
    (_docker_client, "coda.agentflow.sandbox.docker_sandbox"),
    (_k8s_client, "coda.agentflow.sandbox.k8s_sandbox"),
]


@pytest.mark.parametrize("make_client,module", _CLIENTS)
def test_inner_timeout_wrapper_is_reported(monkeypatch, make_client, module) -> None:
    """`timeout` exits 124 when it kills the command; that is the usual timeout path."""
    monkeypatch.setattr(f"{module}.run_interruptible", lambda *a, **k: CommandResult("", "", 124, False))

    result = make_client().execute("sandbox-1", "sleep 999")

    assert result["timed_out"] is True
    assert result["error"] == "Command timed out after 600s"
    assert result["success"] is False


@pytest.mark.parametrize("make_client,module", _CLIENTS)
def test_outer_timeout_is_reported(monkeypatch, make_client, module) -> None:
    monkeypatch.setattr(f"{module}.run_interruptible", lambda *a, **k: CommandResult("partial\n", "", -9, True))

    result = make_client(120).execute("sandbox-1", "sleep 999")

    assert result["timed_out"] is True
    assert result["error"] == "Command timed out after 120s"
    assert result["exit_code"] == -1
    assert result["stdout"] == "partial\n"  # output produced before the kill is kept


@pytest.mark.parametrize("make_client,module", _CLIENTS)
def test_normal_command_is_not_marked_timed_out(monkeypatch, make_client, module) -> None:
    monkeypatch.setattr(f"{module}.run_interruptible", lambda *a, **k: CommandResult("hello\n", "", 0, False))

    result = make_client().execute("sandbox-1", "echo hello")

    assert result["timed_out"] is False
    assert result["error"] == ""
    assert (result["exit_code"], result["success"]) == (0, True)


@pytest.mark.parametrize("make_client,module", _CLIENTS)
def test_nonzero_exit_is_not_a_timeout(monkeypatch, make_client, module) -> None:
    monkeypatch.setattr(f"{module}.run_interruptible", lambda *a, **k: CommandResult("", "boom\n", 2, False))

    result = make_client().execute("sandbox-1", "false")

    assert result["timed_out"] is False
    assert result["error"] == ""
    assert (result["exit_code"], result["success"]) == (2, False)


@pytest.mark.parametrize("make_client,module", _CLIENTS)
def test_cancel_event_reaches_the_command_runner(monkeypatch, make_client, module) -> None:
    seen: dict[str, Any] = {}

    def fake_run(cmd, *, timeout, cancel_event=None):
        seen["cancel_event"] = cancel_event
        return CommandResult("", "", 0, False)

    monkeypatch.setattr(f"{module}.run_interruptible", fake_run)
    event = threading.Event()

    make_client().execute("sandbox-1", "ls", cancel_event=event)

    assert seen["cancel_event"] is event


@pytest.mark.parametrize("make_client,module", _CLIENTS)
def test_cancelled_command_propagates_execution_cancelled(monkeypatch, make_client, module) -> None:
    def raise_cancelled(*args, **kwargs):
        raise ExecutionCancelled("cancelled")

    monkeypatch.setattr(f"{module}.run_interruptible", raise_cancelled)

    with pytest.raises(ExecutionCancelled):
        make_client().execute("sandbox-1", "sleep 999")


# ---------------------------------------------------------------------------
# run_interruptible: timeout and cancellation of the local process
# ---------------------------------------------------------------------------


def test_run_interruptible_returns_output_and_returncode() -> None:
    result = run_interruptible(
        [sys.executable, "-c", "import sys; print('ok'); sys.exit(3)"], timeout=30
    )

    assert (result.stdout, result.returncode, result.timed_out) == ("ok\n", 3, False)


def test_run_interruptible_replaces_undecodable_output() -> None:
    """A command may print bytes that are not UTF-8; that must not raise."""
    result = run_interruptible(
        [sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'ok\\xff\\n')"], timeout=30
    )

    assert result.stdout == "ok\ufffd\n"


def test_run_interruptible_reports_timeout_and_keeps_partial_output() -> None:
    result = run_interruptible(
        [sys.executable, "-u", "-c", "print('partial'); import time; time.sleep(30)"], timeout=1
    )

    assert result.timed_out is True
    assert "partial" in result.stdout


def test_run_interruptible_kills_the_command_when_cancelled() -> None:
    cancel = threading.Event()
    threading.Timer(0.2, cancel.set).start()

    start = time.monotonic()
    with pytest.raises(ExecutionCancelled):
        run_interruptible(
            [sys.executable, "-c", "import time; time.sleep(30)"], timeout=60, cancel_event=cancel
        )

    assert time.monotonic() - start < 10



# ---------------------------------------------------------------------------
# Exit-time cleanup: sandboxes are labelled and deleted in bulk
# ---------------------------------------------------------------------------


def test_close_and_delete_all_closes_every_client_before_deleting() -> None:
    from coda.agentflow.sandbox.base import close_and_delete_all

    clients = [_FakeClient(), _FakeClient()]
    closed_at_delete: list[list[bool]] = []
    for client in clients:
        client.delete_all = lambda: closed_at_delete.append([c.closed for c in clients])

    close_and_delete_all(clients, timeout_seconds=5)

    assert closed_at_delete == [[True, True], [True, True]]


def test_close_and_delete_all_survives_a_failing_or_slow_backend(caplog) -> None:
    import threading
    import time

    from coda.agentflow.sandbox.base import RUN_LABEL, close_and_delete_all

    release = threading.Event()
    failing, slow = _FakeClient(), _FakeClient()  # failing: no bulk delete implemented
    slow.delete_all = lambda: release.wait(10)

    start = time.monotonic()
    try:
        close_and_delete_all([failing, slow], timeout_seconds=0.1)
    finally:
        release.set()

    assert time.monotonic() - start < 5
    assert "cannot delete its sandboxes in bulk" in caplog.text
    assert RUN_LABEL in caplog.text  # tells the operator what to clean up by hand


def test_close_and_delete_all_sweeps_once_per_run_label() -> None:
    """Data sources share one run label; their clients must not repeat the same sweep."""
    from coda.agentflow.sandbox.base import close_and_delete_all

    swept: list[str] = []

    class _Labelled(_FakeClient):
        def __init__(self, label: str) -> None:
            super().__init__()
            self.label = label
            self.delete_all = lambda: swept.append(self.label)

        @property
        def sweep_key(self):
            return (self.label,)

    first, twin, other = _Labelled("run-a"), _Labelled("run-a"), _Labelled("run-b")

    close_and_delete_all([first, twin, other], timeout_seconds=5)

    assert sorted(swept) == ["run-a", "run-b"]
    assert first.closed and twin.closed and other.closed


def test_docker_labels_containers_and_removes_them_by_label(monkeypatch) -> None:
    from coda.agentflow.sandbox.base import RUN_LABEL

    client = _docker_client()
    calls: list[list[str]] = []

    def fake_run(cmd, *args, **kwargs):
        calls.append(cmd)
        return _completed(0, stdout="cid1\ncid2\n" if cmd[1] == "ps" else "cid1\n")

    monkeypatch.setattr(subprocess, "run", fake_run)
    client.create(image="img")
    client.delete_all()

    run_cmd = calls[0]
    assert run_cmd[run_cmd.index("--label") + 1] == RUN_LABEL
    assert ["docker", "ps", "-aq", "--filter", f"label={RUN_LABEL}"] in calls
    assert calls[-1] == ["docker", "rm", "-f", "cid1", "cid2"]


def test_docker_container_started_after_close_is_removed(monkeypatch) -> None:
    client = _docker_client()
    calls: list[list[str]] = []

    def fake_run(cmd, *args, **kwargs):
        calls.append(cmd)
        client.close()  # exit-time cleanup lands while `docker run` is in flight
        return _completed(0, stdout="cid1\n")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="closed while creating"):
        client.create(image="img")

    assert calls[-1] == ["docker", "rm", "-f", "cid1"]


@pytest.mark.parametrize("make_client", [_docker_client, _k8s_client])
def test_closed_client_refuses_to_create(monkeypatch, make_client) -> None:
    client = make_client()
    client.close()
    calls: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, *a, **k: calls.append(cmd) or _completed(0))

    with pytest.raises(RuntimeError, match="is closed"):
        client.create(image="img")

    assert calls == []


def test_docker_uses_the_run_id_from_config(monkeypatch) -> None:
    from coda.agentflow.sandbox.base import RUN_LABEL_KEY
    from coda.agentflow.sandbox.docker_sandbox import DockerSandboxClient

    client = DockerSandboxClient.from_config({"run_id": "run-abc"})
    calls: list[list[str]] = []

    def fake_run(cmd, *args, **kwargs):
        calls.append(cmd)
        return _completed(0, stdout="cid1\n")

    monkeypatch.setattr(subprocess, "run", fake_run)
    client.create(image="img")
    client.delete_all()

    run_cmd = calls[0]
    assert run_cmd[run_cmd.index("--label") + 1] == f"{RUN_LABEL_KEY}=run-abc"
    assert ["docker", "ps", "-aq", "--filter", f"label={RUN_LABEL_KEY}=run-abc"] in calls


def test_docker_sweep_key_groups_clients_with_the_same_label() -> None:
    """Data sources share the run label, so their containers are swept once."""
    from coda.agentflow.sandbox.docker_sandbox import DockerSandboxClient

    first = DockerSandboxClient.from_config({"run_id": "run-abc"})
    twin = DockerSandboxClient.from_config({"run_id": "run-abc"})
    other = DockerSandboxClient.from_config({"run_id": "run-xyz"})

    assert first.sweep_key == twin.sweep_key
    assert first.sweep_key != other.sweep_key

