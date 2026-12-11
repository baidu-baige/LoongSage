"""Unit tests for the timing metrics logged by coda/utils/tracking.py.

Run: python -m pytest tests/ut/utils/test_tracking.py -v
"""

import numbers

import pytest

from coda.utils import tracking


class _RecordingTracker:
    """Minimal stand-in for the Tracking singleton that records every log call."""

    def __init__(self):
        """Start with no recorded calls."""
        self.calls = []

    def log(self, data, step):
        """Record one ``{metric: value}`` payload and its step."""
        self.calls.append((dict(data), step))


@pytest.fixture
def recorder(monkeypatch):
    """Replace the Tracking singleton lookup so nothing is logged for real."""
    rec = _RecordingTracker()
    monkeypatch.setattr(tracking.Tracking, "get_instance", classmethod(lambda cls: rec))
    return rec


def _logged_metrics(recorder):
    """Merge every recorded payload: the accumulator tracks one metric per call."""
    metrics = {}
    for payload, _step in recorder.calls:
        metrics.update(payload)
    return metrics


class TestTimeMarker:
    """timing/* values must be numbers: backends validate them as such."""

    def test_logs_a_number(self, recorder):
        """The value reaches track() as a number, not a pre-formatted string."""
        with tracking.time_marker("rollout", step=3):
            pass

        metrics, step = recorder.calls[0]
        assert step == 3
        assert isinstance(metrics["timing/rollout"], numbers.Number)
        assert not isinstance(metrics["timing/rollout"], bool)

    def test_is_reported_on_the_console_line(self, recorder):
        """The console backend only formats numbers, so a string value is silently lost."""
        with tracking.time_marker("rollout", step=3):
            pass

        metrics, step = recorder.calls[0]
        assert "timing/rollout:" in tracking.concat_dict_to_str(metrics, step=step)

    def test_is_accepted_by_mlflow(self, recorder):
        """mlflow.log_metrics rejects non-numeric values, which aborts the training step."""
        validation = pytest.importorskip("mlflow.utils.validation")

        with tracking.time_marker("rollout", step=3):
            pass

        metrics, step = recorder.calls[0]
        validation._validate_metric(
            "timing/rollout", metrics["timing/rollout"], timestamp=0, step=step
        )


class TestTimeMarkerAcc:
    """The accumulating variant reports the same numeric metrics on exit."""

    def test_logs_a_number(self, recorder):
        """Accumulated timings are logged as numbers."""
        with tracking.TimeMarkerAcc(step=5) as timers:
            with timers("rollout"):
                pass

        assert {step for _payload, step in recorder.calls} == {5}
        assert isinstance(_logged_metrics(recorder)["timing/rollout"], numbers.Number)

    def test_reports_every_timer_except_the_internal_wait_clock(self, recorder):
        """Only real phase timings are reported; ``wait`` is derived into perf/wait_ratio."""
        with tracking.TimeMarkerAcc(step=7) as timers:
            with timers("rollout"):
                pass
            with timers("train"):
                pass

        metrics = _logged_metrics(recorder)
        assert set(metrics) == {"timing/rollout", "timing/train"}
        assert all(isinstance(value, numbers.Number) for value in metrics.values())
