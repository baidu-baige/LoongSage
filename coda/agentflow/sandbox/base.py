"""Stateless sandbox backend interface."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from typing import Any

logger = logging.getLogger(__name__)

# Every sandbox this process creates carries this label, so they can all be deleted
# on exit without tracking ids -- or by hand, if the process was killed outright.
RUN_LABEL_KEY = "loongsage.sandbox/run-id"
RUN_ID = uuid.uuid4().hex[:12]
RUN_LABEL = f"{RUN_LABEL_KEY}={RUN_ID}"


def decode_output(data: bytes | str | None) -> str:
    """Return `data` as text; `TimeoutExpired` carries bytes (or None) even with `text=True`."""
    if isinstance(data, bytes):
        return data.decode(errors="replace")
    return data or ""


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

    def _check_open(self, sandbox_id: str) -> None:
        """Delete a just-created sandbox if the client was closed meanwhile.

        `delete_all` cannot see a sandbox the backend did not know yet when it ran.
        """
        if self.closed:
            self.delete(sandbox_id)
            raise RuntimeError(f"{type(self).__name__} closed while creating {sandbox_id}")


def close_and_delete_all(clients: Iterable[SandboxClient], timeout_seconds: float) -> None:
    """Close `clients` and delete every sandbox this process created through them.

    All clients are closed before the first delete. Each `delete_all` runs in a
    daemon thread, so a slow backend cannot keep the process alive past the deadline.
    """
    clients = list(clients)
    if not clients:
        return
    logger.info("[shutdown] deleting the sandboxes of %d client(s) labelled %s", len(clients), RUN_LABEL)
    for client in clients:
        client.close()

    def delete_all(client: SandboxClient) -> None:
        try:
            client.delete_all()
        except Exception as exc:
            logger.warning("[shutdown] %s failed to delete its sandboxes: %s", type(client).__name__, exc)

    threads = [threading.Thread(target=delete_all, args=(client,), daemon=True) for client in clients]
    for thread in threads:
        thread.start()
    deadline = time.monotonic() + timeout_seconds
    for thread in threads:
        thread.join(max(0.0, deadline - time.monotonic()))
    if any(thread.is_alive() for thread in threads):
        logger.warning(
            "[shutdown] sandbox cleanup not finished after %ss; leftovers carry label %s",
            timeout_seconds, RUN_LABEL)
