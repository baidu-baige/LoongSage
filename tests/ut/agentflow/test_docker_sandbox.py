"""Unit tests for DockerSandboxClient.execute."""

import shlex
import sys
import threading
import types
from pathlib import Path

import pytest

try:
    import coda.agentflow.sandbox.docker_sandbox as docker_sandbox
    from coda.agentflow.sandbox.base import CommandResult
    from coda.agentflow.sandbox.docker_sandbox import DockerSandboxClient
except ModuleNotFoundError as exc:
    if exc.name != "ray":
        raise
    # Lightweight test environments without ray cannot execute coda.agentflow.__init__
    # (which eagerly imports AgentFlow -> agent_worker -> ray). Register a minimal
    # package stub so coda.agentflow.sandbox can be imported directly.
    import coda

    _pkg = types.ModuleType("coda.agentflow")
    _pkg.__path__ = [str(Path(__file__).resolve().parents[3] / "coda" / "agentflow")]
    sys.modules["coda.agentflow"] = _pkg
    coda.agentflow = _pkg
    import coda.agentflow.sandbox.docker_sandbox as docker_sandbox
    from coda.agentflow.sandbox.base import CommandResult
    from coda.agentflow.sandbox.docker_sandbox import DockerSandboxClient


def _mock_run_interruptible(monkeypatch, result: CommandResult | None = None):
    """Replace run_interruptible in docker_sandbox with a recorder."""
    calls: list[tuple[list[str], float, threading.Event | None]] = []
    canned = result or CommandResult(stdout="ok\n", stderr="", returncode=0, timed_out=False)

    def _fake(cmd, *, timeout, cancel_event=None):
        calls.append((cmd, timeout, cancel_event))
        return canned

    monkeypatch.setattr(docker_sandbox, "run_interruptible", _fake)
    return calls


@pytest.mark.parametrize(
    "command",
    [
        "sleep 10 && echo done",
        "true ; sleep 10 ; echo after",
        "seq 1 5 | wc -l",
    ],
)
def test_execute_wraps_compound_commands_in_bash_c_under_timeout(monkeypatch, command):
    calls = _mock_run_interruptible(monkeypatch)
    client = DockerSandboxClient(working_dir="/testbed", timeout=30)

    res = client.execute("container-1234567890", command)

    assert res["success"] is True
    assert len(calls) == 1
    cmd, timeout, _ = calls[0]
    assert cmd[:5] == ["docker", "exec", "container-1234567890", "bash", "-c"]
    assert cmd[5] == f"cd /testbed && timeout 30 bash -c {shlex.quote(command)}"
    assert timeout == 40


@pytest.mark.parametrize(
    "command",
    [
        "cd subdir && pwd",
        "export FOO=bar && echo $FOO",
        "if [ -d /testbed ]; then echo yes; fi",
    ],
)
def test_execute_wraps_shell_builtins_in_bash_c(monkeypatch, command):
    calls = _mock_run_interruptible(monkeypatch)
    client = DockerSandboxClient(working_dir="/testbed", timeout=60)

    client.execute("cid-123", command)

    cmd, _, _ = calls[0]
    expected = f"cd /testbed && timeout 60 bash -c {shlex.quote(command)}"
    assert cmd[5] == expected


@pytest.mark.parametrize(
    ("workdir", "command"),
    [
        ("/work dir/sub'dir", "echo 'hello world' && echo \"nested\""),
        (None, "python -c 'print(\"it\\'s ok\")' | grep ok"),
        ("/testbed", "FOO='a b' BAR=\"c $HOME\"; printf '%s\\n' \"$FOO\" `uname`"),
    ],
)
def test_execute_quotes_workdir_and_command_safely(monkeypatch, workdir, command):
    calls = _mock_run_interruptible(monkeypatch)
    client = DockerSandboxClient(working_dir="/testbed", timeout=45)

    client.execute("cid-123", command, workdir=workdir)

    cmd, _, _ = calls[0]
    expected_cwd = workdir or "/testbed"
    assert cmd[5] == f"cd {shlex.quote(expected_cwd)} && timeout 45 bash -c {shlex.quote(command)}"

    # Parsing the outer bash -c string yields: cd <cwd> && timeout 45 bash -c <command>
    tokens = shlex.split(cmd[5])
    assert tokens == ["cd", expected_cwd, "&&", "timeout", "45", "bash", "-c", command]


def test_execute_handles_in_container_timeout_exit_124(monkeypatch):
    calls = _mock_run_interruptible(
        monkeypatch,
        CommandResult(stdout="partial output", stderr="", returncode=124, timed_out=False),
    )
    cancel = threading.Event()
    client = DockerSandboxClient(working_dir="/testbed", timeout=15)

    res = client.execute("cid-123", "sleep 30 && echo never", cancel_event=cancel)

    assert len(calls) == 1
    assert calls[0][1] == 25
    assert calls[0][2] is cancel
    assert res == {
        "stdout": "partial output",
        "stderr": "",
        "exit_code": 124,
        "success": False,
        "timed_out": True,
        "error": "Command timed out after 15s",
    }


def test_execute_handles_outer_run_interruptible_timeout(monkeypatch):
    _mock_run_interruptible(
        monkeypatch,
        CommandResult(stdout="", stderr="killed", returncode=-9, timed_out=True),
    )
    client = DockerSandboxClient(working_dir="/testbed", timeout=20)

    res = client.execute("cid-123", "sleep 100")

    assert res == {
        "stdout": "",
        "stderr": "killed",
        "exit_code": -1,
        "success": False,
        "timed_out": True,
        "error": "Command timed out after 20s",
    }


def test_execute_returns_nonzero_exit_without_timeout(monkeypatch):
    _mock_run_interruptible(
        monkeypatch,
        CommandResult(stdout="", stderr="not found", returncode=2, timed_out=False),
    )
    client = DockerSandboxClient(working_dir="/testbed", timeout=20)

    res = client.execute("cid-123", "ls /missing")

    assert res == {
        "stdout": "",
        "stderr": "not found",
        "exit_code": 2,
        "success": False,
        "timed_out": False,
        "error": "",
    }
