"""Unit tests for built-in SGLang speculative decoding support (P1)."""

import pytest
from omegaconf import OmegaConf

from coda.backends.sglang.speculative import (
    SpeculativeMetricsParser,
    apply_speculative_overlay,
    speculative_weight_update_selector,
    validate_speculative_config,
)


def _config(
    *,
    enable=True,
    apply_to="auto",
    regular=1,
    prefill=0,
    decode=0,
    spec=None,
    sglang_args=None,
    trainer=None,
    multimodal=False,
):
    rollout_opts = {
        "enable": enable,
        "apply_to": apply_to,
        "algorithm": "eagle3",
        "draft_model_path": "/draft",
        "num_steps": 3,
        "eagle_topk": 1,
        "num_draft_tokens": 4,
    }
    if spec:
        rollout_opts.update(spec)
    sglang = {"load_format": "dummy"}
    if sglang_args:
        sglang.update(sglang_args)
    return OmegaConf.create(
        {
            "rollout": {
                "sglang_args": sglang,
                "sglang_replicas": {
                    "regular": {"num_nodes": regular, "sglang_args": {}},
                    "prefill": {"num_nodes": prefill, "sglang_args": {}},
                    "decode": {"num_nodes": decode, "sglang_args": {}},
                },
            },
            "speculative": {"rollout": rollout_opts},
            "trainer": trainer or {},
            "algorithm": {},
            "multimodal": {"enable": multimodal},
        }
    )


def test_valid_config_passes():
    validate_speculative_config(_config())


def test_disabled_is_noop_and_keeps_legacy_passthrough():
    config = _config(enable=False, sglang_args={"speculative_algorithm": "EAGLE3"})
    validate_speculative_config(config)
    apply_speculative_overlay(config)
    assert (
        config.rollout.sglang_replicas.regular.sglang_args.get("speculative_algorithm")
        is None
    )


def test_missing_draft_path_raises():
    config = _config(spec={"draft_model_path": None})
    with pytest.raises(ValueError, match="draft_model_path"):
        validate_speculative_config(config)


def test_nextn_without_draft_path_is_allowed():
    config = _config(spec={"algorithm": "nextn", "draft_model_path": None})
    validate_speculative_config(config)
    apply_speculative_overlay(config)
    args = config.rollout.sglang_replicas.regular.sglang_args
    assert args["speculative_algorithm"] == "NEXTN"
    assert args["speculative_draft_load_format"] == "auto"


def test_dummy_target_load_forces_draft_auto_and_metrics():
    config = _config()
    validate_speculative_config(config)
    apply_speculative_overlay(config)
    args = config.rollout.sglang_replicas.regular.sglang_args
    assert args["speculative_algorithm"] == "EAGLE3"
    assert args["speculative_draft_load_format"] == "auto"
    assert args["speculative_draft_model_path"] == "/draft"
    assert args["enable_metrics"] is True


def test_explicit_draft_load_format_is_kept():
    config = _config(spec={"draft_load_format": "safetensors"})
    validate_speculative_config(config)
    apply_speculative_overlay(config)
    args = config.rollout.sglang_replicas.regular.sglang_args
    assert args["speculative_draft_load_format"] == "safetensors"


def test_replica_dummy_load_format_forces_draft_auto():
    config = _config(spec={"draft_load_format": None})
    config.rollout.sglang_args.load_format = "auto"
    config.rollout.sglang_replicas.regular.sglang_args = OmegaConf.create(
        {"load_format": "dummy"}
    )
    validate_speculative_config(config)
    apply_speculative_overlay(config)
    args = config.rollout.sglang_replicas.regular.sglang_args
    assert args["load_format"] == "dummy"
    assert args["speculative_draft_load_format"] == "auto"


def test_pd_auto_applies_decode_and_mirrors_prefill_coordination():
    config = _config(regular=0, prefill=1, decode=1)
    validate_speculative_config(config)
    config.rollout.sglang_replicas.prefill.sglang_args = OmegaConf.create(
        {"speculative_algorithm": "LEGACY", "disaggregation_mode": "prefill"}
    )
    apply_speculative_overlay(config)

    decode = config.rollout.sglang_replicas.decode.sglang_args
    prefill = config.rollout.sglang_replicas.prefill.sglang_args
    assert decode["speculative_algorithm"] == "EAGLE3"
    assert prefill["speculative_algorithm"] == "EAGLE3"
    assert prefill["speculative_draft_model_path"] == "/draft"
    assert prefill["disaggregation_mode"] == "prefill"


def test_pd_ngram_uses_decode_only_and_strips_prefill():
    config = _config(
        regular=0,
        prefill=1,
        decode=1,
        spec={"algorithm": "ngram", "draft_model_path": None},
    )
    validate_speculative_config(config)
    apply_speculative_overlay(config)
    decode = config.rollout.sglang_replicas.decode.sglang_args
    prefill = config.rollout.sglang_replicas.prefill.sglang_args
    assert decode["speculative_algorithm"] == "NGRAM"
    assert "speculative_algorithm" not in prefill


def test_apply_to_validation():
    with pytest.raises(ValueError, match="apply_to=regular"):
        validate_speculative_config(_config(regular=0, prefill=1, decode=1, apply_to="regular"))
    with pytest.raises(ValueError, match="apply_to=decode"):
        validate_speculative_config(_config(regular=1, apply_to="decode"))
    with pytest.raises(ValueError, match="apply_to"):
        validate_speculative_config(_config(apply_to="prefill"))


def test_legacy_sglang_args_conflict_raises():
    config = _config(sglang_args={"speculative_algorithm": "EAGLE3"})
    with pytest.raises(ValueError, match="legacy fields"):
        validate_speculative_config(config)


def test_explicit_dummy_draft_load_format_raises():
    config = _config(spec={"draft_load_format": "dummy"})
    with pytest.raises(ValueError, match="draft_load_format=dummy"):
        validate_speculative_config(config)


def test_replica_level_legacy_speculative_args_raise():
    config = _config()
    config.rollout.sglang_replicas.decode.sglang_args = OmegaConf.create(
        {"speculative_algorithm": "LEGACY"}
    )
    with pytest.raises(ValueError, match="legacy fields"):
        validate_speculative_config(config)


def test_r3_requires_explicit_opt_in():
    config = _config(trainer={"use_rollout_routing_replay": True})
    with pytest.raises(ValueError, match="unverified"):
        validate_speculative_config(config)

    config = _config(
        trainer={"use_rollout_routing_replay": True},
        spec={"allow_unverified_combinations": True},
    )
    validate_speculative_config(config)


def test_multimodal_requires_explicit_opt_in():
    config = _config(multimodal=True)
    with pytest.raises(ValueError, match="unverified"):
        validate_speculative_config(config)


def test_reserved_and_unknown_options_raise():
    with pytest.raises(ValueError, match="must be set via speculative.rollout"):
        validate_speculative_config(
            _config(spec={"options": {"speculative_algorithm": "EAGLE"}})
        )
    with pytest.raises(ValueError, match="Unsupported speculative.rollout.options"):
        validate_speculative_config(_config(spec={"options": {"not_a_field": 1}}))


def test_selector_is_target_only():
    assert speculative_weight_update_selector(_config()) == "target"


def test_metrics_use_counter_deltas_and_ignore_prefill():
    parser = SpeculativeMetricsParser()

    def raw(verify, length, rate):
        return {
            "decode:0": {
                "worker_type": "decode",
                "metrics": {
                    "prometheus": "\n".join(
                        [
                            f"sglang:spec_verify_calls_total {verify}",
                            f"sglang:spec_accept_length {length}",
                            f"sglang:spec_accept_rate {rate}",
                            "sglang:spec_num_draft_tokens 4",
                        ]
                    )
                },
            },
            "prefill:1": {
                "worker_type": "prefill",
                "metrics": {"prometheus": "sglang:spec_verify_calls_total 999999"},
            },
        }

    first = parser.parse(raw(10, 3.0, 0.75))
    assert first["rollout/speculative/verify_count"] == 10
    assert first["rollout/speculative/accept_rate"] == pytest.approx(0.75)
    assert first["rollout/speculative/accept_length"] == pytest.approx(3.0)
    assert "rollout/speculative/draft_count" not in first
    assert first["rollout/speculative/accept_length/decode"] == pytest.approx(3.0)

    second = parser.parse(raw(20, 2.0, 0.5))
    assert second["rollout/speculative/verify_count"] == 10
    assert second["rollout/speculative/accept_length"] == pytest.approx(2.0)
    assert second["rollout/speculative/accept_rate"] == pytest.approx(0.5)


def test_metrics_ignore_unrelated_spec_gauges():
    parser = SpeculativeMetricsParser()
    raw = {
        "decode:0": {
            "worker_type": "decode",
            "metrics": {
                "prometheus": "\n".join(
                    [
                        "sglang:spec_num_draft_tokens 4",
                        "sglang:spec_block_accept_length 9.0",
                        "sglang:spec_accept_length 3.0",
                    ]
                )
            },
        }
    }
    metrics = parser.parse(raw)
    assert metrics["rollout/speculative/accept_length"] == pytest.approx(3.0)


def test_metrics_fallback_to_server_info_list():
    parser = SpeculativeMetricsParser()
    raw = {
        "regular:0": {
            "worker_type": "regular",
            "metrics": {
                "server_info": {
                    "internal_states": [{"avg_spec_accept_length": 3.5}]
                }
            },
        }
    }
    metrics = parser.parse(raw)
    assert metrics["rollout/speculative/accept_length"] == pytest.approx(3.5)


def test_server_info_sums_verify_count_across_entries():
    parser = SpeculativeMetricsParser()
    raw = {
        "regular:0": {
            "worker_type": "regular",
            "metrics": {
                "server_info": {
                    "internal_states": [
                        {"spec_verify_ct": 10, "avg_spec_accept_length": 3.0},
                        {"spec_verify_ct": 5, "avg_spec_accept_length": 3.0},
                    ]
                }
            },
        }
    }
    metrics = parser.parse(raw)
    assert metrics["rollout/speculative/verify_count"] == 15
    assert metrics["rollout/speculative/accept_length"] == pytest.approx(3.0)


def test_prometheus_verify_count_takes_precedence_over_server_info():
    parser = SpeculativeMetricsParser()
    raw = {
        "regular:0": {
            "worker_type": "regular",
            "metrics": {
                "prometheus": "sglang:spec_verify_calls_total 7\n",
                "server_info": {"internal_states": [{"spec_verify_ct": 100}]},
            },
        }
    }
    metrics = parser.parse(raw)
    assert metrics["rollout/speculative/verify_count"] == 7


def test_metrics_skip_zero_delta_engine_gauges():
    parser = SpeculativeMetricsParser()

    def raw(verify_a, verify_b):
        return {
            "decode:0": {
                "worker_type": "decode",
                "metrics": {
                    "prometheus": (
                        f"sglang:spec_verify_calls_total {verify_a}\n"
                        "sglang:spec_accept_length 4.0\n"
                    )
                },
            },
            "decode:1": {
                "worker_type": "decode",
                "metrics": {
                    "prometheus": (
                        f"sglang:spec_verify_calls_total {verify_b}\n"
                        "sglang:spec_accept_length 1.0\n"
                    )
                },
            },
        }

    parser.parse(raw(10, 5))
    second = parser.parse(raw(20, 5))
    assert second["rollout/speculative/verify_count"] == 10
    assert second["rollout/speculative/accept_length"] == pytest.approx(4.0)


def test_metrics_pair_gauges_per_server_info_entry():
    parser = SpeculativeMetricsParser()
    raw = {
        "regular:0": {
            "worker_type": "regular",
            "metrics": {
                "server_info": {
                    "internal_states": [
                        {"spec_verify_ct": 10, "avg_spec_accept_length": 2.0},
                        {"spec_verify_ct": 30, "avg_spec_accept_length": 4.0},
                    ]
                }
            },
        }
    }
    metrics = parser.parse(raw)
    assert metrics["rollout/speculative/verify_count"] == 40
    assert metrics["rollout/speculative/accept_length"] == pytest.approx(3.5)


def test_metrics_pair_prometheus_series_by_labels():
    parser = SpeculativeMetricsParser()
    raw = {
        "decode:0": {
            "worker_type": "decode",
            "metrics": {
                "prometheus": "\n".join(
                    [
                        'sglang:spec_verify_calls_total{tp_rank="0"} 10',
                        'sglang:spec_accept_length{tp_rank="0"} 2.0',
                        'sglang:spec_verify_calls_total{tp_rank="1"} 30',
                        'sglang:spec_accept_length{tp_rank="1"} 4.0',
                    ]
                )
            },
        }
    }
    metrics = parser.parse(raw)
    assert metrics["rollout/speculative/verify_count"] == 40
    assert metrics["rollout/speculative/accept_length"] == pytest.approx(3.5)


def test_metrics_keep_server_info_gauge_when_prometheus_has_counter():
    parser = SpeculativeMetricsParser()
    raw = {
        "regular:0": {
            "worker_type": "regular",
            "metrics": {
                "prometheus": "sglang:spec_verify_calls_total 7\n",
                "server_info": {
                    "internal_states": [{"avg_spec_accept_length": 3.5}]
                },
            },
        }
    }
    metrics = parser.parse(raw)
    assert metrics["rollout/speculative/verify_count"] == 7
    assert metrics["rollout/speculative/accept_length"] == pytest.approx(3.5)


def test_metrics_preserve_counter_continuity_across_sources():
    parser = SpeculativeMetricsParser()
    engine = {"regular:0": {"worker_type": "regular"}}

    def parse(metrics):
        raw = dict(engine)
        raw["regular:0"] = {"worker_type": "regular", "metrics": metrics}
        return parser.parse(raw)

    first = parse({"prometheus": "sglang:spec_verify_calls_total 100\n"})
    second = parse(
        {"server_info": {"internal_states": [{"spec_verify_ct": 110}]}}
    )
    third = parse({"prometheus": "sglang:spec_verify_calls_total 120\n"})
    assert first["rollout/speculative/verify_count"] == 100
    assert second["rollout/speculative/verify_count"] == 10
    assert third["rollout/speculative/verify_count"] == 10


def test_no_metrics_returns_empty():
    assert SpeculativeMetricsParser().parse({}) == {}
