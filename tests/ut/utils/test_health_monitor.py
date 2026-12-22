"""Unit tests for ``coda.utils.health_monitor.RolloutHealthMonitor``.

Run: python -m pytest tests/ut/utils/test_health_monitor.py -v
"""

import importlib.util
import sys
import threading
import time
import types
from unittest.mock import MagicMock

if importlib.util.find_spec("ray") is None:
    _ray_stub = types.ModuleType("ray")
    _ray_stub.get = MagicMock()
    sys.modules["ray"] = _ray_stub

from coda.utils import health_monitor
from coda.utils.health_monitor import RolloutHealthMonitor


class _FakeReplicaGroup:
    def __init__(self, engines):
        self.engines = engines
        self.all_engines = engines
        self.killed = []

    def kill_engine(self, rollout_engine_id):
        self.killed.append(rollout_engine_id)


class TestRolloutHealthMonitor:
    def test_start_enters_paused_state(self, monkeypatch):
        """start() must set _pause_event so the monitor actually starts paused."""
        engine = MagicMock()
        group = _FakeReplicaGroup([engine])
        monitor = RolloutHealthMonitor(group)
        monitor._check_interval = 0.01
        monitor._check_first_wait = 0.01

        monkeypatch.setattr(health_monitor.ray, "get", MagicMock())

        assert monitor.start() is True
        try:
            assert monitor._pause_event is not None
            assert monitor._pause_event.is_set()
            assert monitor.is_checking_enabled() is False
            # Give the thread a moment; because it is paused, no health check runs.
            time.sleep(0.05)
            engine.health_generate.remote.assert_not_called()
        finally:
            monitor.stop()

    def test_stop_clears_events_when_thread_exits(self):
        """When the monitor thread exits cleanly, stop() nulls out both events."""
        group = _FakeReplicaGroup([MagicMock()])
        monitor = RolloutHealthMonitor(group)
        assert monitor.start() is True

        monitor.stop()
        assert monitor._thread is None
        assert monitor._stop_event is None
        assert monitor._pause_event is None
        assert monitor.is_checking_enabled() is False

    def test_stop_keeps_events_when_ray_get_hangs_past_timeout(self, monkeypatch):
        """If ray.get unblocks after stop() join timeout, the loop must not hit AttributeError."""
        engine = MagicMock()
        group = _FakeReplicaGroup([engine])
        monitor = RolloutHealthMonitor(group)
        monitor._check_interval = 0.01
        monitor._check_timeout = 0.01
        monitor._check_first_wait = 0.0

        entered_ray_get = threading.Event()
        release_ray_get = threading.Event()
        thread_errors = []

        def slow_ray_get(_ref):
            entered_ray_get.set()
            release_ray_get.wait(timeout=5.0)
            return None

        monkeypatch.setattr(health_monitor.ray, "get", slow_ray_get)

        orig_loop = monitor._health_monitor_loop

        def wrapped_loop():
            try:
                orig_loop()
            except BaseException as exc:  # pragma: no cover - regression guard
                thread_errors.append(exc)

        monkeypatch.setattr(monitor, "_health_monitor_loop", wrapped_loop)

        assert monitor.start() is True
        monitor.resume()
        assert entered_ray_get.wait(timeout=2.0)

        worker_thread = monitor._thread
        # Force an immediate join timeout inside stop() while ray.get is still blocked.
        monitor._check_timeout = -5
        monitor._check_interval = 0
        monitor.stop()

        assert worker_thread.is_alive()
        assert monitor._stop_event is not None
        assert monitor._pause_event is not None

        # Unblock ray.get after stop() has returned; thread should exit cleanly.
        release_ray_get.set()
        worker_thread.join(timeout=2.0)

        assert not worker_thread.is_alive()
        assert thread_errors == []
