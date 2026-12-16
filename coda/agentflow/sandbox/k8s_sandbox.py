"""Kubernetes-backed sandbox client implementation."""

from __future__ import annotations

import copy
import logging
import re
import shlex
import subprocess
import threading
import time
import uuid
from typing import Any

from coda.agentflow.sandbox import register_sandbox
from coda.agentflow.sandbox.base import (
    RUN_ID,
    RUN_LABEL_KEY,
    SandboxClient,
    SandboxError,
    run_interruptible,
)
from coda.utils.path_utils import resolve_conf_path

logger = logging.getLogger(__name__)

# kubectl diagnostic noise that leaks into stderr but is unrelated to the
# command executed inside the pod (e.g. API discovery warnings).
_KUBECTL_NOISE_RE = re.compile(
    r"^E\d{4} \d{2}:\d{2}:\d{2}\.\d+ .+ memcache\.go:\d+\]",
)
_KUBECTL_REQUEST_TIMEOUT = "30s"
# Bounds on the kubectl invocations that have no timeout of their own, so an
# unreachable apiserver cannot pin a worker thread forever.
_KUBECTL_TIMEOUT_SECONDS = 30
# Extra time the `kubectl wait` process gets beyond its own --timeout.
_READY_WAIT_GRACE_SECONDS = 30
_FORCE_DELETE_RETRIES = 3
_FORCE_DELETE_BACKOFF_SECONDS = 2


@register_sandbox("k8s")
class K8sSandboxClient(SandboxClient):
    """
    SandboxClient backed by a Kubernetes pod.

    Creates one pod per sandbox instance using `kubectl apply`, executes
    commands via `kubectl exec`, and deletes the pod on `delete()`.
    """

    def __init__(
        self,
        namespace: str = "default",
        working_dir: str = "/rl-sandbox",
        command_exec_timeout_seconds: int = 120,
        sandbox_creation_timeout_seconds: int = 120,
        kubeconfig: str | None = None,
        pod_manifest: dict | None = None,
        run_id: str = RUN_ID,
    ) -> None:
        """Initialize K8sSandboxClient with namespace, working dir, timeouts, and credentials.

        Args:
            pod_manifest: Pod manifest applied via `kubectl apply`. Follows standard
                Kubernetes pod manifest structure. namespace is read from
                `metadata.namespace`; the container image is injected at create() time.
                `metadata.generateName` is used as the pod name prefix
                (default "rl-sandbox"). See conf/k8s/pod_manifest.yaml for the full example.
            run_id: Label value that marks the pods this client creates and sweeps.
                Agent workers inherit the driver's id so one delete_all covers the
                whole run.
        """
        self.namespace = namespace
        self.working_dir = working_dir
        self.command_exec_timeout_seconds = command_exec_timeout_seconds
        self.sandbox_creation_timeout_seconds = sandbox_creation_timeout_seconds
        self.kubeconfig = kubeconfig
        self.pod_manifest = pod_manifest or {}
        self.run_id = run_id
        self.run_label = f"{RUN_LABEL_KEY}={run_id}"

    # ------------------------------------------------------------------
    # SandboxClient interface
    # ------------------------------------------------------------------

    @classmethod
    def from_config(
        cls,
        sandbox_config: dict[str, Any],
        **kwargs: Any,
    ) -> "K8sSandboxClient":
        """Construct a K8sSandboxClient from sandbox config dict."""
        kubeconfig = resolve_conf_path(sandbox_config.get("kubeconfig"))
        pod_manifest_path = resolve_conf_path(sandbox_config.get("pod_manifest_path"))
        pod_manifest = None
        if pod_manifest_path:
            import yaml
            with open(pod_manifest_path) as f:
                pod_manifest = yaml.safe_load(f)

        namespace = (pod_manifest or {}).get("metadata", {}).get("namespace", "default")
        return cls(
            namespace=namespace,
            working_dir=sandbox_config.get("working_dir", "/rl-sandbox"),
            command_exec_timeout_seconds=sandbox_config.get("command_exec_timeout_seconds", 120),
            sandbox_creation_timeout_seconds=sandbox_config.get("sandbox_creation_timeout_seconds", 120),
            kubeconfig=kubeconfig,
            pod_manifest=pod_manifest,
            run_id=sandbox_config.get("run_id", RUN_ID),
        )

    def create(self, image: str | None = None, **kwargs) -> str:
        """Start a pod with the given image.

        Args:
            image: Docker image to run.

        Returns:
            Pod name.
        """
        if not image:
            raise ValueError("K8sSandboxClient.create() requires an image")
        if self.closed:
            raise RuntimeError("K8sSandboxClient is closed; not creating a pod")

        # Derive pod name from pod_manifest.metadata.generateName if set.
        generate_name = (
            self.pod_manifest.get("metadata", {}).get("generateName", "rl-sandbox-")
        )
        prefix = generate_name.rstrip("-")
        pod_name = f"{prefix}-{uuid.uuid4().hex[:10]}"
        logger.info("Create pod %s from image %s", pod_name, image)

        # Build a complete pod manifest from pod_manifest so that all fields
        # (command, env, imagePullPolicy, tolerations, nodeSelector, etc.) are applied correctly.
        manifest = copy.deepcopy(self.pod_manifest)
        manifest.setdefault("apiVersion", "v1")
        manifest.setdefault("kind", "Pod")
        metadata = manifest.setdefault("metadata", {})
        # generateName was only used to derive the pod name above; keep it out
        # of the applied manifest so it doesn't conflict with name.
        metadata.pop("generateName", None)
        metadata["name"] = pod_name
        metadata.setdefault("namespace", self.namespace)
        metadata["labels"] = {**(metadata.get("labels") or {}), RUN_LABEL_KEY: self.run_id}
        # inject image into the first container
        containers = manifest.setdefault("spec", {}).setdefault("containers", [{}])
        containers[0]["image"] = image

        import yaml as _yaml
        manifest_yaml = _yaml.dump(manifest, default_flow_style=False)
        apply_cmd = self._kubectl(["apply", "-f", "-"], request_timeout=_KUBECTL_REQUEST_TIMEOUT)
        try:
            result = subprocess.run(
                apply_cmd,
                input=manifest_yaml,
                capture_output=True,
                text=True,
                timeout=_KUBECTL_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired as exc:
            # The apiserver may have accepted the object after the client gave up.
            self._force_delete(pod_name)
            raise SandboxError(
                f"kubectl apply timed out after {_KUBECTL_TIMEOUT_SECONDS}s for pod {pod_name}"
            ) from exc
        if result.returncode != 0:
            raise SandboxError(
                f"kubectl apply failed for pod {pod_name}: {result.stderr.strip()}"
            )
        self._check_open(pod_name)

        # Wait for pod to be Running
        logger.info("Waiting for pod %s to be ready ...", pod_name)
        wait_cmd = self._kubectl([
            "wait",
            f"pod/{pod_name}",
            "--for", "condition=Ready",
            "--namespace", self.namespace,
            f"--timeout={self.sandbox_creation_timeout_seconds}s",
        ])
        try:
            wait_result = subprocess.run(
                wait_cmd,
                capture_output=True,
                text=True,
                timeout=self.sandbox_creation_timeout_seconds + _READY_WAIT_GRACE_SECONDS,
            )
        except subprocess.TimeoutExpired as exc:
            self._force_delete(pod_name)
            raise SandboxError(
                f"kubectl wait for pod {pod_name} timed out after "
                f"{self.sandbox_creation_timeout_seconds + _READY_WAIT_GRACE_SECONDS}s"
            ) from exc
        if wait_result.returncode != 0:
            self._force_delete(pod_name)
            raise SandboxError(
                f"Pod {pod_name} did not become Ready within {self.sandbox_creation_timeout_seconds}s: "
                f"{wait_result.stderr.strip()}"
            )

        logger.info("Pod %s is ready", pod_name)
        # Create /root/.venv → /opt/miniconda3/envs/testbed
        try:
            venv_result = subprocess.run(
                self._kubectl([
                    "exec", pod_name,
                    "--namespace", self.namespace,
                    "--",
                    "ln", "-sf", "/testbed/.venv", "/root/.venv",
                ]),
                capture_output=True,
                timeout=_KUBECTL_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            logger.warning("Could not create /root/.venv symlink in pod %s: timed out", pod_name)
        else:
            if venv_result.returncode != 0:
                logger.warning(
                    "Could not create /root/.venv symlink in pod %s: %s",
                    pod_name,
                    venv_result.stderr.decode(errors="replace").strip(),
                )

        return pod_name

    def execute(
        self,
        sandbox_id: str,
        command: str,
        workdir: str | None = None,
        *,
        cancel_event: threading.Event | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        """Run a bash command inside the pod.

        Args:
            command: Shell command string.
            workdir: Working directory override (defaults to self.working_dir).
            cancel_event: When set, the kubectl process is killed and
                `ExecutionCancelled` is raised, so a cancelled attempt's agent thread
                stops instead of waiting out the command timeout.

        Returns:
            Dict with stdout, stderr, exit_code, success, timed_out, error keys.
            ``timed_out`` is True when the command exhausted the timeout budget,
            and ``error`` then holds a human-readable reason for the agent.
        """
        cwd = workdir or self.working_dir
        cmd = f"cd {shlex.quote(cwd)} && timeout {self.command_exec_timeout_seconds} bash -c {shlex.quote(command)}"
        logger.debug("[%s] %s", sandbox_id, cmd)

        timeout_message = f"Command timed out after {self.command_exec_timeout_seconds}s"
        exec_cmd = self._kubectl(["exec", sandbox_id, "--namespace", self.namespace, "--", "bash", "-c", cmd])
        result = run_interruptible(
            exec_cmd,
            timeout=self.command_exec_timeout_seconds + 10,
            cancel_event=cancel_event,
        )
        if result.timed_out:
            logger.error("Command timed out after %ds: %s", self.command_exec_timeout_seconds + 10, cmd)
            return {
                "stdout": result.stdout,
                "stderr": result.stderr,
                "exit_code": -1,
                "success": False,
                "timed_out": True,
                "error": timeout_message,
            }
        # The in-pod `timeout` wrapper exits 124 when it kills the command. It fires
        # before the outer subprocess timeout, so this is the usual timeout path.
        timed_out = result.returncode == 124
        return {
            "stdout": result.stdout,
            "stderr": self._filter_kubectl_noise(result.stderr),
            "exit_code": result.returncode,
            "success": result.returncode == 0,
            "timed_out": timed_out,
            "error": timeout_message if timed_out else "",
        }

    def delete(self, sandbox_id: str, **kwargs) -> None:
        """Delete the identified pod."""
        self._force_delete(sandbox_id)

    @property
    def sweep_key(self) -> tuple[Any, ...]:
        """Clients sweeping the same label in the same cluster delete the same pods."""
        return (type(self), self.kubeconfig, self.namespace, self.run_label)

    def delete_all(self) -> None:
        """Delete every pod this client's run label matches, whatever state it is in."""
        delete_cmd = self._kubectl(
            [
                "delete", "pod",
                "--selector", self.run_label,
                "--namespace", self.namespace,
                "--force",
                "--grace-period=0",
                "--wait=false",
            ],
            request_timeout=_KUBECTL_REQUEST_TIMEOUT,
        )
        error = self._delete_with_retry(delete_cmd, what=f"pods labelled {self.run_label}")
        if error is not None:
            raise RuntimeError(
                f"kubectl delete --selector {self.run_label} failed after "
                f"{_FORCE_DELETE_RETRIES} attempts: {error}"
            )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _kubectl(self, args: list[str], *, request_timeout: str | None = None) -> list[str]:
        """Build a kubectl command list, prepending kubeconfig and optional request timeout."""
        cmd = ["kubectl"]
        if self.kubeconfig:
            cmd += ["--kubeconfig", self.kubeconfig]
        if request_timeout:
            cmd += [f"--request-timeout={request_timeout}"]
        return cmd + args

    def _force_delete(self, pod_name: str) -> None:
        """Force-delete a pod by name, retrying on transient apiserver failures."""
        delete_cmd = self._kubectl(
            [
                "delete", "pod", pod_name,
                "--namespace", self.namespace,
                "--force",
                "--grace-period=0",
            ],
            request_timeout=_KUBECTL_REQUEST_TIMEOUT,
        )
        error = self._delete_with_retry(delete_cmd, what=f"pod {pod_name}", missing_ok=True)
        if error is not None:
            logger.error(
                "Giving up deleting pod %s after %d attempts; pod may leak. Last error: %s",
                pod_name, _FORCE_DELETE_RETRIES, error,
            )

    def _delete_with_retry(
        self, delete_cmd: list[str], *, what: str, missing_ok: bool = False
    ) -> str | None:
        """Run a force-delete command, retrying on timeouts and apiserver failures.

        ``what`` names the target in logs. ``missing_ok`` treats a NotFound failure
        as success: deleting by name and by label race with other deleters, so an
        already-absent pod is not an error. Returns None on success, else the last
        stderr, leaving the caller to decide between raising and only logging.
        """
        last_stderr = ""
        for attempt in range(1, _FORCE_DELETE_RETRIES + 1):
            logger.info("Deleting %s (attempt %d/%d)", what, attempt, _FORCE_DELETE_RETRIES)
            try:
                result = subprocess.run(
                    delete_cmd, capture_output=True, text=True,
                    timeout=_KUBECTL_TIMEOUT_SECONDS,
                )
            except subprocess.TimeoutExpired:
                last_stderr = f"kubectl delete timed out after {_KUBECTL_TIMEOUT_SECONDS}s"
                logger.warning("Delete %s timed out (attempt %d/%d)", what, attempt, _FORCE_DELETE_RETRIES)
            else:
                if result.returncode == 0:
                    logger.info("Deleted %s: %s", what, result.stdout.strip())
                    return None
                last_stderr = (result.stderr or "").strip()
                if missing_ok and ("NotFound" in last_stderr or "not found" in last_stderr):
                    logger.info("%s already gone: %s", what, last_stderr)
                    return None
                logger.warning(
                    "Delete %s failed (attempt %d/%d, rc=%d): %s",
                    what, attempt, _FORCE_DELETE_RETRIES, result.returncode, last_stderr,
                )
            if attempt < _FORCE_DELETE_RETRIES:
                time.sleep(_FORCE_DELETE_BACKOFF_SECONDS * attempt)
        return last_stderr

    @staticmethod
    def _filter_kubectl_noise(stderr: str) -> str:
        """Remove kubectl diagnostic lines (e.g. memcache.go) from stderr."""
        if not stderr:
            return stderr
        return "\n".join(
            line for line in stderr.splitlines()
            if not _KUBECTL_NOISE_RE.match(line)
        )
