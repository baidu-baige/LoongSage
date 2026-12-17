"""Unit tests for SGLang engine metrics and weight-update selector.

sglang is stubbed so these tests run in CPU-only CI as well.
"""

import sys
import types
from unittest.mock import MagicMock, Mock, patch

import pytest

_ORIGINAL_SYS_MODULES: dict[str, object] = {}
_ORIGINAL_PARENT_ATTRS: dict[str, tuple[str, bool, object]] = {}

SglangEngine = None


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
    global SglangEngine
    for name in [
        "ray",
        "requests",
        "sglang",
        "sglang.srt",
        "sglang.srt.server_args",
        "sglang.srt.utils",
        "sglang.srt.utils.auth",
        "coda.backends.rollout_worker",
        "coda.backends.sglang.engine",
    ]:
        _capture_module(name)
    ray_stub = _stub("ray")
    ray_stub.remote = lambda *args, **kwargs: (lambda cls: cls)
    ray_stub.get = lambda refs: refs
    ray_stub.util = MagicMock()
    _stub("requests", post=MagicMock(), get=MagicMock())
    _stub("sglang")
    _stub("sglang.srt")
    _stub("sglang.srt.server_args", ServerArgs=MagicMock())
    _stub("sglang.srt.utils", kill_process_tree=MagicMock())
    _stub("sglang.srt.utils.auth", admin_auth_headers=MagicMock(return_value={}))

    _forget_module("coda.backends.rollout_worker")
    _forget_module("coda.backends.sglang.engine")
    from coda.backends.sglang.engine import SglangEngine as _SglangEngine

    SglangEngine = _SglangEngine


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


def _engine(node_rank=0):
    engine = object.__new__(SglangEngine)
    engine.node_rank = node_rank
    engine.server_host = "127.0.0.1"
    engine.server_port = 12345
    engine._cache_flushed = True
    engine.tp_size = 1
    return engine


def test_get_speculative_metrics_collects_server_info_and_prometheus():
    engine = _engine()
    server_info = Mock(status_code=200)
    server_info.json.return_value = {"speculative": {"accept_length": 3.0}}
    metrics = Mock(status_code=200, text="sglang:spec_verify_calls_total 10\n")

    with patch(
        "coda.backends.sglang.engine.requests.get",
        side_effect=[server_info, metrics],
    ):
        result = engine.get_speculative_metrics()

    assert result["server_info"] == {"speculative": {"accept_length": 3.0}}
    assert result["prometheus"].startswith("sglang:spec_verify_calls_total")


def test_get_speculative_metrics_non_node0_is_empty():
    engine = _engine(node_rank=1)
    with patch("coda.backends.sglang.engine.requests.get") as get:
        assert engine.get_speculative_metrics() == {}
    get.assert_not_called()


def test_get_speculative_metrics_swallows_failures():
    engine = _engine()
    with patch(
        "coda.backends.sglang.engine.requests.get",
        side_effect=RuntimeError("boom"),
    ):
        assert engine.get_speculative_metrics() == {}


def test_update_weights_uses_single_selector():
    engine = _engine()
    engine._make_request = Mock(return_value={})

    engine.update_weights_from_channel({"weight_version": "7"}, "all")

    calls = engine._make_request.call_args_list
    assert calls[0].args == ("begin_weight_update", {"selector": "all"})
    assert calls[1].args[1]["selector"] == "all"
    assert calls[2].args == ("end_weight_update", {})


def test_update_weights_rejects_list_selector():
    engine = _engine()
    engine._make_request = Mock(return_value={})

    with pytest.raises(ValueError, match="Invalid weight-update selector"):
        engine.update_weights_from_channel({"weight_version": "7"}, ["target"])

    engine._make_request.assert_not_called()
