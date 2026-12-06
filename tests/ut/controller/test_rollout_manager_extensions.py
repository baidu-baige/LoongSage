"""Unit tests for rollout extension integration in RolloutManager."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

pytest.importorskip("sglang", reason="SGLang is not installed")
from coda.controller.rollout_manager import RolloutManager  # noqa: E402


class _SelectorExt:
    def __init__(self, selector):
        self.selector = selector

    def weight_update_selector(self, config):
        return self.selector


class _MetricsExt:
    def __init__(self):
        self.raw = None

    def step_metrics(self, raw, worker_types):
        self.raw = raw
        return {"rollout/fake/accept_length": 3.0}


def test_weight_selector_defaults_to_target():
    manager = object.__new__(RolloutManager)
    manager.extensions = []
    assert manager._weight_update_selector() == "target"


def test_weight_selector_conflict_raises():
    manager = object.__new__(RolloutManager)
    manager.extensions = [_SelectorExt("target"), _SelectorExt("all")]
    with pytest.raises(ValueError, match="disagree"):
        manager._weight_update_selector()


def test_weight_selector_invalid_raises():
    manager = object.__new__(RolloutManager)
    manager.extensions = [_SelectorExt("bogus")]
    with pytest.raises(ValueError, match="Invalid rollout extension weight selector"):
        manager._weight_update_selector()


def test_get_extension_metrics_parses_raw_actor_payload():
    ext = _MetricsExt()
    engine = Mock()
    engine.get_engine_metrics.remote.return_value = "metrics-ref"
    replica = SimpleNamespace(worker_type="decode", engines=[engine])

    manager = object.__new__(RolloutManager)
    manager.extensions = [ext]
    manager.replica_groups = [replica]

    with patch(
        "coda.controller.rollout_manager.ray.get",
        return_value=[{"prometheus": "sglang:spec_accept_length 3.0\n"}],
    ):
        metrics = manager.get_extension_metrics(weight_version=7)

    assert metrics == {"rollout/fake/accept_length": 3.0}
    assert ext.raw["decode:0"]["worker_type"] == "decode"
    assert ext.raw["decode:0"]["weight_version"] == 7


def test_get_extension_metrics_handles_ray_failure():
    engine = Mock()
    engine.get_engine_metrics.remote.return_value = "metrics-ref"
    replica = SimpleNamespace(worker_type="decode", engines=[engine])

    manager = object.__new__(RolloutManager)
    manager.extensions = [_MetricsExt()]
    manager.replica_groups = [replica]

    with patch(
        "coda.controller.rollout_manager.ray.get",
        side_effect=RuntimeError("timeout"),
    ):
        assert manager.get_extension_metrics() == {}
