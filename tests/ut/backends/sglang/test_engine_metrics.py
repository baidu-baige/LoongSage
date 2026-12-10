"""Unit tests for SGLang engine metrics and weight-update selector."""

from unittest.mock import Mock, patch

import pytest

pytest.importorskip("sglang", reason="SGLang is not installed")

from coda.backends.sglang.engine import SglangEngine  # noqa: E402


def _engine(node_rank=0):
    engine = object.__new__(SglangEngine)
    engine.node_rank = node_rank
    engine.server_host = "127.0.0.1"
    engine.server_port = 12345
    engine._cache_flushed = True
    engine.tp_size = 1
    return engine


def test_get_engine_metrics_collects_server_info_and_prometheus():
    engine = _engine()
    server_info = Mock(status_code=200)
    server_info.json.return_value = {"speculative": {"accept_length": 3.0}}
    metrics = Mock(status_code=200, text="sglang:spec_verify_calls_total 10\n")

    with patch(
        "coda.backends.sglang.engine.requests.get",
        side_effect=[server_info, metrics],
    ):
        result = engine.get_engine_metrics()

    assert result["server_info"] == {"speculative": {"accept_length": 3.0}}
    assert result["prometheus"].startswith("sglang:spec_verify_calls_total")


def test_get_engine_metrics_non_node0_is_empty():
    engine = _engine(node_rank=1)
    with patch("coda.backends.sglang.engine.requests.get") as get:
        assert engine.get_engine_metrics() == {}
    get.assert_not_called()


def test_get_engine_metrics_swallows_failures():
    engine = _engine()
    with patch(
        "coda.backends.sglang.engine.requests.get",
        side_effect=RuntimeError("boom"),
    ):
        assert engine.get_engine_metrics() == {}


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
