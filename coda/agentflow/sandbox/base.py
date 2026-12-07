"""Stateless sandbox backend interface."""

from __future__ import annotations

import logging
import subprocess
import threading
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple

logger = logging.getLogger(__name__)

# Every sandbox this process creates carries this label, so they can all be deleted
# on exit without tracking ids -- or by hand, if the process was killed outright.
RUN_LABEL_KEY = "loongsage.sandbox/run-id"
RUN_ID = uuid.uuid4().hex[:12]
RUN_LABEL = f"{RUN_LABEL_KEY}={RUN_ID}"


class SandboxError(RuntimeError):
    """The sandbox backend could not create or start an instance."""


class ExecutionCancelled(RuntimeError):
    """A sandbox command was stopped because its agent attempt was cancelled."""


class CommandResult(NamedTuple):
    stdout: str
    stderr: str
    returncode: int
    timed_out: bool


def run_interruptible(
    cmd: list[str], *, timeout: float, cancel_event: threading.Event | None = None
) -> CommandResult:
    """Run `cmd`, killing it as soon as `cancel_event` fires.

    `subprocess.run` can only be stopped by its own timeout, which leaves a cancelled
    agent thread blocked for up to `timeout` seconds. A watcher thread kills the child
    as soon as the attempt is cancelled; that case raises `ExecutionCancelled`, while
    `timed_out` reports the regular timeout.
    """
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace"
    )
    if cancel_event is not None:
        threading.Thread(target=_kill_when_set, args=(proc, cancel_event), daemon=True).start()
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout, stderr = proc.communicate()
        timed_out = True
    if cancel_event is not None and cancel_event.is_set():
        raise ExecutionCancelled(f"command cancelled: {cmd}")
    return CommandResult(stdout or "", stderr or "", proc.returncode, timed_out)


def _kill_when_set(proc: subprocess.Popen, cancel_event: threading.Event) -> None:
    """Kill `proc` once `cancel_event` fires; exit when the process finishes first."""
    while proc.poll() is None:
        if cancel_event.wait(0.2):
            proc.kill()
            return


class SandboxClient(ABC):
    """Backend connector that can manage multiple sandbox instances."""

    closed = False  # set by close(); a closed client keeps no sandbox it creates

    @classmethod
    def from_config(cls, sandbox_config: Mapping[str, Any], **kwargs: Any) -> "SandboxClient":
        """Construct a backend client from framework configuration."""
        config = dict(sandbox_config)
        config.pop("type", None)
        return cls(**config)

    @abstractmethod
    def create(self, **kwargs: Any) -> str:
        """Create a sandbox instance and return its backend identifier."""

    @abstractmethod
    def execute(self, sandbox_id: str, command: str, **kwargs: Any) -> dict[str, Any]:
        """Execute a shell command in the identified sandbox."""

    @abstractmethod
    def delete(self, sandbox_id: str, **kwargs: Any) -> None:
        """Destroy the identified sandbox; a missing resource is a success."""

    def delete_all(self) -> None:
        """Delete every sandbox labelled `RUN_LABEL`, including ones still starting."""
        raise NotImplementedError(f"{type(self).__name__} cannot delete its sandboxes in bulk")

    def close(self) -> None:
        """Stop keeping new sandboxes; called before `delete_all` when the process exits."""
        self.closed = True

    @property
    def sweep_key(self) -> tuple[Any, ...]:
        """Identify the sandboxes `delete_all()` removes.

        Clients with the same key sweep the same set, so exit-time cleanup runs one
        `delete_all` per key instead of one per client. Backends that label their
        sandboxes return a key built from the label; by default each client is
        treated as sweeping its own set.
        """
        return (id(self),)

    def _check_open(self, sandbox_id: str) -> None:
        """Delete a just-created sandbox if the client was closed meanwhile.

        `delete_all` cannot see a sandbox the backend did not know yet when it ran.
        """
        if self.closed:
            self.delete(sandbox_id)
            raise RuntimeError(f"{type(self).__name__} closed while creating {sandbox_id}")


def close_and_delete_all(clients: Iterable[SandboxClient], timeout_seconds: float) -> None:
    """Close `clients` and delete every sandbox this process created through them.

    All clients are closed before the first delete. Each distinct sweep runs in a
    daemon thread, so a slow backend cannot keep the process alive past the deadline.
    """
    clients = list(clients)
    if not clients:
        return
    logger.info("[shutdown] deleting the sandboxes of %d client(s) labelled %s", len(clients), RUN_LABEL)
    for client in clients:
        client.close()
    # Data sources share one run label, so their clients would each run the same
    # sweep against the backend. Keep one client per sweep key; all are closed above.
    sweeps: dict[tuple[Any, ...], SandboxClient] = {}
    for client in clients:
        sweeps.setdefault(client.sweep_key, client)

    def delete_all(client: SandboxClient) -> None:
        try:
            client.delete_all()
        except Exception as exc:
            logger.warning("[shutdown] %s failed to delete its sandboxes: %s", type(client).__name__, exc)

    threads = [threading.Thread(target=delete_all, args=(client,), daemon=True) for client in sweeps.values()]
    for thread in threads:
        thread.start()
    deadline = time.monotonic() + timeout_seconds
    for thread in threads:
        thread.join(max(0.0, deadline - time.monotonic()))
    if any(thread.is_alive() for thread in threads):
        logger.warning(
            "[shutdown] sandbox cleanup not finished after %ss; leftovers carry label %s",
            timeout_seconds, RUN_LABEL)
