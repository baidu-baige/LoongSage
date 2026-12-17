"""Unit tests for the timing metrics logged by coda/utils/tracking.py.

Run: python -m pytest tests/ut/utils/test_tracking.py -v
"""

import importlib.util
import numbers
import sys
import types
from unittest.mock import MagicMock

import pytest


def _ensure_stub_modules():
    """Provide minimal stubs for optional tracking backends when not installed."""
    if importlib.util.find_spec("mlflow") is None and "mlflow" not in sys.modules:
        sys.modules["mlflow"] = types.ModuleType("mlflow")
    if importlib.util.find_spec("pandas") is None and "pandas" not in sys.modules:
        sys.modules["pandas"] = types.ModuleType("pandas")
    if importlib.util.find_spec("wandb") is None and "wandb" not in sys.modules:
        wandb_stub = types.ModuleType("wandb")
        wandb_stub.run = None
        wandb_stub.init = MagicMock()
        wandb_stub.Settings = MagicMock(side_effect=lambda **kw: kw)
        wandb_stub.define_metric = MagicMock()
        wandb_stub.finish = MagicMock()
        sys.modules["wandb"] = wandb_stub


_ensure_stub_modules()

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


class TestTimeTracker:
    """@time_tracker must handle uninitialized torch.distributed and rank filtering."""

    def test_logs_when_distributed_not_initialized(self, recorder, monkeypatch):
        monkeypatch.setattr(tracking.torch.distributed, "is_available", lambda: True)
        monkeypatch.setattr(tracking.torch.distributed, "is_initialized", lambda: False)
        get_rank = MagicMock(side_effect=AssertionError("get_rank should not be called"))
        monkeypatch.setattr(tracking.torch.distributed, "get_rank", get_rank)

        @tracking.time_tracker("my_phase")
        def work(step):
            return "ok"

        assert work(step=4) == "ok"
        get_rank.assert_not_called()
        metrics, step = recorder.calls[0]
        assert step == 4
        assert isinstance(metrics["timing/my_phase"], numbers.Number)

    def test_skips_non_zero_rank_when_distributed_initialized(self, recorder, monkeypatch):
        monkeypatch.setattr(tracking.torch.distributed, "is_available", lambda: True)
        monkeypatch.setattr(tracking.torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(tracking.torch.distributed, "get_rank", lambda: 1)

        @tracking.time_tracker("rank_phase")
        def work(step):
            return "ok"

        assert work(step=2) == "ok"
        assert recorder.calls == []

    def test_logs_rank_zero_when_distributed_initialized(self, recorder, monkeypatch):
        monkeypatch.setattr(tracking.torch.distributed, "is_available", lambda: True)
        monkeypatch.setattr(tracking.torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(tracking.torch.distributed, "get_rank", lambda: 0)

        @tracking.time_tracker("rank0_phase")
        def work(step):
            return "ok"

        assert work(step=9) == "ok"
        assert len(recorder.calls) == 1
        assert recorder.calls[0][1] == 9


class TestInitWandbNullArgs:
    """wandb_args: null in YAML must not raise TypeError."""

    def test_init_wandb_handles_null_wandb_args(self, monkeypatch):
        captured = {}

        class _FakeRun:
            id = "run-123"

        def fake_init(**kwargs):
            captured["init_kwargs"] = kwargs
            return _FakeRun()

        monkeypatch.setattr(tracking.wandb, "init", fake_init)
        monkeypatch.setattr(tracking.wandb, "Settings", lambda **kw: kw)
        monkeypatch.setattr(tracking.wandb, "define_metric", lambda *a, **kw: None)
        monkeypatch.setattr(tracking.wandb, "finish", lambda **kw: None, raising=False)

        instance = object.__new__(tracking.Tracking)
        instance.logger = {}
        config_dict = {
            "tracking": {
                "wandb_run_id": None,
                "wandb_args": None,
            }
        }
        instance._init_wandb(config_dict, "proj", "exp")

        assert instance.wandb_run_id == "run-123"
        assert captured["init_kwargs"]["settings"] == {"x_primary": True}


class _FakeWandbTable:
    """Minimal stand-in for wandb.Table enforcing equal column/row lengths."""

    def __init__(self, columns, data=None):
        self.columns = list(columns)
        self.data = []
        if data is not None:
            for row in data:
                if len(row) != len(self.columns):
                    raise ValueError(
                        f"Row length {len(row)} != column count {len(self.columns)}"
                    )
                self.data.append(list(row))

    def add_data(self, *row):
        if len(row) != len(self.columns):
            raise ValueError(
                f"Row length {len(row)} != column count {len(self.columns)}"
            )
        self.data.append(list(row))


class TestValidationGenerationsLogger:
    """Changing len(trajectories) across steps must not mismatch table columns."""

    def _make_fake_wandb(self):
        fake_wandb = types.SimpleNamespace()
        fake_wandb.Table = _FakeWandbTable
        fake_wandb.run = object()
        fake_wandb.logged = []
        fake_wandb.log = lambda payload, step: fake_wandb.logged.append((payload, step))
        return fake_wandb

    def test_growing_and_shrinking_trajectories(self):
        vlogger = tracking.ValidationGenerationsLogger()
        fake_wandb = self._make_fake_wandb()

        # Step 1: 1 trajectory (4 columns)
        vlogger._log_generations_to_wandb([("in1", "out1", 0.5)], step=1, wandb=fake_wandb)
        assert vlogger.validation_table.columns == ["step", "input_1", "output_1", "score_1"]
        assert vlogger.validation_table.data == [[1, "in1", "out1", 0.5]]

        # Step 2: 2 trajectories (grows to 7 columns; step 1 row padded with None)
        vlogger._log_generations_to_wandb(
            [("in2a", "out2a", 0.8), ("in2b", "out2b", 0.9)],
            step=2,
            wandb=fake_wandb,
        )
        assert len(vlogger.validation_table.columns) == 7
        assert vlogger.validation_table.data == [
            [1, "in1", "out1", 0.5, None, None, None],
            [2, "in2a", "out2a", 0.8, "in2b", "out2b", 0.9],
        ]

        # Step 3: 1 trajectory (keeps 7 columns; step 3 row padded with None)
        vlogger._log_generations_to_wandb([("in3", "out3", 1.0)], step=3, wandb=fake_wandb)
        assert len(vlogger.validation_table.columns) == 7
        assert vlogger.validation_table.data == [
            [1, "in1", "out1", 0.5, None, None, None],
            [2, "in2a", "out2a", 0.8, "in2b", "out2b", 0.9],
            [3, "in3", "out3", 1.0, None, None, None],
        ]

        # Step 4: 0 trajectories (keeps 7 columns; step 4 row padded with None)
        vlogger._log_generations_to_wandb([], step=4, wandb=fake_wandb)
        assert len(vlogger.validation_table.columns) == 7
        assert vlogger.validation_table.data[-1] == [4, None, None, None, None, None, None]
