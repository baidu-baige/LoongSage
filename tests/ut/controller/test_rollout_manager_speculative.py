"""Unit tests for built-in speculative decoding integration in RolloutManager.

ray/sglang are stubbed so the tests run in CPU-only CI as well.
"""

import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
from omegaconf import OmegaConf

_ORIGINAL_SYS_MODULES: dict[str, object] = {}
_ORIGINAL_PARENT_ATTRS: dict[str, tuple[str, bool, object]] = {}

RolloutManager = None
SpeculativeMetricsParser = None


def _stub(name: str, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


def _forget_module(name: str) -> None:
    sys.modules.pop(name, None)
    parent_name, _, attribute = name.rpartition(".")
    parent = sys.modules.get(parent_name)
    if parent is not None and hasattr(parent, attribute):
        delattr(parent, attribute)


def _capture_module(name: str) -> None:
    _ORIGINAL_SYS_MODULES[name] = sys.modules.get(name)
    parent_name, _, attribute = name.rpartition(".")
    parent = sys.modules.get(parent_name)
    if parent is not None and hasattr(parent, attribute):
        _ORIGINAL_PARENT_ATTRS[name] = (parent_name, True, getattr(parent, attribute))
    else:
        _ORIGINAL_PARENT_ATTRS[name] = (parent_name, False, None)


def setup_module(module):
    global RolloutManager, SpeculativeMetricsParser
    for name in [
        "ray",
        "requests",
        "coda.utils.tracking",
        "sglang",
        "sglang.srt",
        "sglang.srt.constants",
        "sglang.srt.server_args",
        "sglang.srt.utils",
        "sglang.srt.utils.auth",
        "coda.controller.rollout_manager",
        "coda.backends.rollout_worker",
        "coda.backends.sglang.engine",
        "coda.backends.replica_group",
        "coda.utils.health_monitor",
    ]:
        _capture_module(name)

    ray_stub = _stub("ray")
    ray_stub.wait = lambda refs, num_returns=None, timeout=None: (list(refs), [])
    ray_stub.get = lambda ref: ref
    ray_stub.remote = lambda *args, **kwargs: MagicMock()
    ray_stub.kill = MagicMock()
    ray_stub.util = MagicMock()
    _stub("requests", post=MagicMock(), get=MagicMock())
    _stub(
        "coda.utils.tracking",
        track=lambda *args, **kwargs: (lambda fn: fn),
        configure_tracking=MagicMock(),
        time_marker=MagicMock(),
        TimeMarkerAcc=MagicMock(),
    )
    _stub("sglang")
    _stub("sglang.srt")
    _stub(
        "sglang.srt.constants",
        GPU_MEMORY_TYPE_CUDA_GRAPH="cuda_graph",
        GPU_MEMORY_TYPE_KV_CACHE="kv_cache",
        GPU_MEMORY_TYPE_WEIGHTS="weights",
    )
    _stub("sglang.srt.server_args", ServerArgs=MagicMock())
    _stub("sglang.srt.utils", kill_process_tree=MagicMock())
    _stub("sglang.srt.utils.auth", admin_auth_headers=MagicMock(return_value={}))
    _stub("coda.utils.health_monitor", RolloutHealthMonitor=MagicMock())

    for name in (
        "coda.controller.rollout_manager",
        "coda.backends.rollout_worker",
        "coda.backends.replica_group",
        "coda.backends.sglang.engine",
    ):
        _forget_module(name)

    from coda.backends.sglang.speculative import (
        SpeculativeMetricsParser as _SpeculativeMetricsParser,
    )
    from coda.controller.rollout_manager import RolloutManager as _RolloutManager

    RolloutManager = _RolloutManager
    SpeculativeMetricsParser = _SpeculativeMetricsParser


def teardown_module(module):
    for name, original in _ORIGINAL_SYS_MODULES.items():
        if original is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = original
    for name, (parent_name, had_attr, original_attr) in _ORIGINAL_PARENT_ATTRS.items():
        parent = sys.modules.get(parent_name)
        if parent is None:
            continue
        _, _, attribute = name.rpartition(".")
        if had_attr:
            setattr(parent, attribute, original_attr)
        elif hasattr(parent, attribute):
            delattr(parent, attribute)


def _cfg(enable=True, metrics=True):
    return OmegaConf.create(
        {
            "speculative": {
                "rollout": {
                    "enable": enable,
                    "metrics": {"enabled": metrics},
                }
            }
        }
    )


def test_weight_selector_is_target():
    manager = object.__new__(RolloutManager)
    manager.config = _cfg()
    assert manager._weight_update_selector() == "target"


def test_get_speculative_metrics_parses_decode_and_skips_prefill():
    decode_engine = Mock()
    decode_engine.get_speculative_metrics.remote.return_value = "decode-ref"
    prefill_engine = Mock()
    prefill_engine.get_speculative_metrics.remote.return_value = "prefill-ref"

    manager = object.__new__(RolloutManager)
    manager.config = _cfg()
    manager._spec_metrics_parser = SpeculativeMetricsParser()
    manager.replica_groups = [
        SimpleNamespace(worker_type="decode", engines=[decode_engine]),
        SimpleNamespace(worker_type="prefill", engines=[prefill_engine]),
    ]

    with patch(
        "coda.controller.rollout_manager.ray.wait",
        return_value=(["decode-ref"], []),
    ) as ray_wait, patch(
        "coda.controller.rollout_manager.ray.get",
        return_value={"prometheus": "sglang:spec_accept_length 3.0\n"},
    ) as ray_get:
        metrics = manager.get_speculative_metrics(weight_version=7)

    assert metrics == {
        "rollout/speculative/accept_length": 3.0,
        "rollout/speculative/accept_length/decode": 3.0,
    }
    assert ray_wait.call_args.args[0] == ["decode-ref"]
    assert ray_get.call_args.args[0] == "decode-ref"
    prefill_engine.get_speculative_metrics.remote.assert_not_called()


def test_get_speculative_metrics_disabled_skips_collection():
    manager = object.__new__(RolloutManager)
    manager.config = _cfg(enable=False)
    manager._spec_metrics_parser = SpeculativeMetricsParser()
    manager.replica_groups = [
        SimpleNamespace(worker_type="regular", engines=[Mock()]),
    ]

    with patch("coda.controller.rollout_manager.ray.wait") as ray_wait, patch(
        "coda.controller.rollout_manager.ray.get"
    ) as ray_get:
        assert manager.get_speculative_metrics() == {}
    ray_wait.assert_not_called()
    ray_get.assert_not_called()


def test_get_speculative_metrics_handles_ray_failure():
    engine = Mock()
    engine.get_speculative_metrics.remote.return_value = "ref"
    manager = object.__new__(RolloutManager)
    manager.config = _cfg()
    manager._spec_metrics_parser = SpeculativeMetricsParser()
    manager.replica_groups = [SimpleNamespace(worker_type="decode", engines=[engine])]

    with patch(
        "coda.controller.rollout_manager.ray.get",
        side_effect=RuntimeError("engine error"),
    ):
        assert manager.get_speculative_metrics() == {}


def test_get_speculative_metrics_keys_stay_stable_when_a_slot_is_empty():
    engine0 = Mock()
    engine0.get_speculative_metrics.remote.return_value = "ref0"
    engine1 = Mock()
    engine1.get_speculative_metrics.remote.return_value = "ref1"

    manager = object.__new__(RolloutManager)
    manager.config = _cfg()
    manager._spec_metrics_parser = SpeculativeMetricsParser()
    replica = SimpleNamespace(worker_type="decode", engines=[engine0, engine1])
    manager.replica_groups = [replica]

    results = {
        "ref0": {
            "prometheus": (
                "sglang:spec_verify_calls_total 10\n"
                "sglang:spec_accept_length 2.0\n"
            )
        },
        "ref1": {
            "prometheus": (
                "sglang:spec_verify_calls_total 100\n"
                "sglang:spec_accept_length 4.0\n"
            )
        },
    }
    with patch(
        "coda.controller.rollout_manager.ray.get",
        side_effect=lambda ref: results[ref],
    ):
        manager.get_speculative_metrics()

    replica.engines = [None, engine1]
    results["ref1"] = {
        "prometheus": (
            "sglang:spec_verify_calls_total 105\n"
            "sglang:spec_accept_length 4.0\n"
        )
    }
    with patch(
        "coda.controller.rollout_manager.ray.get",
        side_effect=lambda ref: results[ref],
    ) as ray_get:
        metrics = manager.get_speculative_metrics()

    assert ray_get.call_args.args[0] == "ref1"
    assert metrics["rollout/speculative/verify_count"] == 5


def test_get_speculative_metrics_keeps_healthy_engines_on_partial_failure():
    engine0 = Mock()
    engine0.get_speculative_metrics.remote.return_value = "ref0"
    engine1 = Mock()
    engine1.get_speculative_metrics.remote.return_value = "ref1"

    manager = object.__new__(RolloutManager)
    manager.config = _cfg()
    manager._spec_metrics_parser = SpeculativeMetricsParser()
    manager.replica_groups = [
        SimpleNamespace(worker_type="decode", engines=[engine0, engine1])
    ]

    def get(ref):
        if ref == "ref0":
            raise RuntimeError("engine error")
        return {"prometheus": "sglang:spec_accept_length 3.0\n"}

    with patch(
        "coda.controller.rollout_manager.ray.wait",
        return_value=(["ref0", "ref1"], []),
    ), patch(
        "coda.controller.rollout_manager.ray.get",
        side_effect=get,
    ):
        metrics = manager.get_speculative_metrics()

    assert metrics["rollout/speculative/accept_length"] == 3.0


def test_get_speculative_metrics_resets_baseline_for_recovered_actor():
    old_engine = Mock()
    old_engine.get_speculative_metrics.remote.return_value = "old-ref"
    new_engine = Mock()
    new_engine.get_speculative_metrics.remote.return_value = "new-ref"

    manager = object.__new__(RolloutManager)
    manager.config = _cfg()
    manager._spec_metrics_parser = SpeculativeMetricsParser()
    replica = SimpleNamespace(worker_type="decode", engines=[old_engine])
    manager.replica_groups = [replica]

    with patch(
        "coda.controller.rollout_manager.ray.get",
        return_value={"prometheus": "sglang:spec_verify_calls_total 100\n"},
    ):
        manager.get_speculative_metrics()

    replica.engines = [new_engine]
    with patch(
        "coda.controller.rollout_manager.ray.get",
        return_value={"prometheus": "sglang:spec_verify_calls_total 120\n"},
    ):
        metrics = manager.get_speculative_metrics()

    assert metrics["rollout/speculative/verify_count"] == 120
