"""Unit tests for the kubectl-backed sandbox client."""

import subprocess

import pytest
import yaml

from coda.agentflow.sandbox.base import RUN_ID, RUN_LABEL, RUN_LABEL_KEY, SandboxError
from coda.agentflow.sandbox.k8s_sandbox import K8sSandboxClient


def _client(monkeypatch):
    client = K8sSandboxClient(
        namespace="ns",
        pod_manifest={"metadata": {"generateName": "sbx-"}},
        sandbox_creation_timeout_seconds=30,
    )
    deleted = []
    monkeypatch.setattr(client, "_force_delete", deleted.append)
    return client, deleted


def _configured_client() -> K8sSandboxClient:
    """A client with the label/delete paths left intact."""
    return K8sSandboxClient.from_config({})


def _completed(returncode: int = 0, stdout: str = "", stderr: str = ""):
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


def _ok(cmd, **kwargs):
    return _completed()


def _fail(cmd, **kwargs):
    return _completed(1, stderr="boom")


def test_create_returns_pod_name_when_ready(monkeypatch):
    client, deleted = _client(monkeypatch)
    timeouts = []

    def _run(cmd, **kwargs):
        timeouts.append(kwargs.get("timeout"))
        return _ok(cmd, **kwargs)

    monkeypatch.setattr(
        "coda.agentflow.sandbox.k8s_sandbox.subprocess.run", _run
    )

    pod_name = client.create(image="img:1")
    assert pod_name.startswith("sbx-")
    assert deleted == []
    # apply, wait and the symlink exec are all bounded.
    assert all(timeout is not None for timeout in timeouts)


def test_apply_failure_raises_sandbox_error(monkeypatch):
    client, deleted = _client(monkeypatch)
    monkeypatch.setattr(
        "coda.agentflow.sandbox.k8s_sandbox.subprocess.run", _fail
    )

    with pytest.raises(SandboxError):
        client.create(image="img:1")
    assert deleted == []


def test_apply_timeout_deletes_pod_and_raises_sandbox_error(monkeypatch):
    client, deleted = _client(monkeypatch)

    def _timeout(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr(
        "coda.agentflow.sandbox.k8s_sandbox.subprocess.run", _timeout
    )

    with pytest.raises(SandboxError):
        client.create(image="img:1")
    assert len(deleted) == 1 and deleted[0].startswith("sbx-")


def test_labels_pods_and_deletes_them_by_label(monkeypatch):
    client = _configured_client()
    calls: list[tuple[list[str], str | None]] = []

    def fake_run(cmd, *args, **kwargs):
        calls.append((cmd, kwargs.get("input")))
        return _completed(stdout='pod "a" force deleted\npod "b" force deleted\n')

    monkeypatch.setattr(subprocess, "run", fake_run)
    client.create(image="img")
    client.delete_all()

    manifest = yaml.safe_load(next(stdin for cmd, stdin in calls if "apply" in cmd))
    assert manifest["metadata"]["labels"][RUN_LABEL_KEY] == RUN_ID
    delete_cmd = calls[-1][0]
    assert delete_cmd[delete_cmd.index("--selector") + 1] == RUN_LABEL
    assert {"--force", "--grace-period=0", "--wait=false", "--request-timeout=30s"} <= set(delete_cmd)


def test_delete_all_retries_transient_api_server_failure(monkeypatch):
    client = _configured_client()
    attempts = 0

    def fake_run(cmd, *args, **kwargs):
        nonlocal attempts
        if "delete" not in cmd:
            return _completed()
        attempts += 1
        if attempts < 3:
            return _completed(1, stderr="Unable to connect to the server: i/o timeout")
        return _completed(stdout='pod "a" force deleted\n')

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr("coda.agentflow.sandbox.k8s_sandbox.time.sleep", lambda _: None)

    client.delete_all()

    assert attempts == 3


def test_pod_applied_after_close_is_deleted(monkeypatch):
    client = _configured_client()
    deleted: list[list[str]] = []

    def fake_run(cmd, *args, **kwargs):
        if "apply" in cmd:
            client.close()  # exit-time cleanup lands before the apiserver knows the pod
        if "delete" in cmd:
            deleted.append(cmd)
        return _completed()

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="closed while creating"):
        client.create(image="img")

    assert len(deleted) == 1


def test_run_label_survives_an_empty_labels_field(monkeypatch):
    client = K8sSandboxClient(pod_manifest={"metadata": {"labels": None}})
    applied: list[str] = []

    def fake_run(cmd, *args, **kwargs):
        if "apply" in cmd:
            applied.append(kwargs["input"])
        return _completed()

    monkeypatch.setattr(subprocess, "run", fake_run)
    client.create(image="img")

    assert yaml.safe_load(applied[0])["metadata"]["labels"] == {RUN_LABEL_KEY: RUN_ID}


def test_uses_the_run_id_from_config(monkeypatch):
    """Agent workers inherit the driver's run id so one sweep covers the whole run."""
    client = K8sSandboxClient.from_config({"run_id": "run-abc"})
    calls: list[tuple[list[str], str | None]] = []

    def fake_run(cmd, *args, **kwargs):
        calls.append((cmd, kwargs.get("input")))
        return _completed()

    monkeypatch.setattr(subprocess, "run", fake_run)
    client.create(image="img")
    client.delete_all()

    manifest = yaml.safe_load(next(stdin for cmd, stdin in calls if "apply" in cmd))
    assert manifest["metadata"]["labels"][RUN_LABEL_KEY] == "run-abc"
    delete_cmd = next(cmd for cmd, _ in calls if "delete" in cmd)
    assert delete_cmd[delete_cmd.index("--selector") + 1] == f"{RUN_LABEL_KEY}=run-abc"


def test_ready_wait_failure_deletes_pod_and_raises_sandbox_error(monkeypatch):
    client, deleted = _client(monkeypatch)
    calls = iter([_ok, _fail])

    def _run(cmd, **kwargs):
        # Every kubectl invocation must be bounded by a subprocess timeout.
        assert kwargs.get("timeout") is not None
        return next(calls)(cmd, **kwargs)

    monkeypatch.setattr(
        "coda.agentflow.sandbox.k8s_sandbox.subprocess.run", _run
    )

    with pytest.raises(SandboxError):
        client.create(image="img:1")
    assert len(deleted) == 1 and deleted[0].startswith("sbx-")


def test_sweep_key_groups_clients_sweeping_the_same_pods():
    """Data sources in one cluster share the label, so their pods are swept once."""
    first = K8sSandboxClient(namespace="ns")
    twin = K8sSandboxClient(namespace="ns")
    other_ns = K8sSandboxClient(namespace="other")
    other_run = K8sSandboxClient(namespace="ns", run_id="run-abc")

    assert first.sweep_key == twin.sweep_key
    assert len({first.sweep_key, other_ns.sweep_key, other_run.sweep_key}) == 3
