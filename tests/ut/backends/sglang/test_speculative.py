"""Unit tests for built-in SGLang speculative decoding support (P1)."""

import pytest
from omegaconf import OmegaConf

from coda.backends.sglang.speculative import (
    apply_speculative_overlay,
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
            "algorithm": {},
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


def test_dummy_target_load_forces_draft_auto():
    config = _config()
    validate_speculative_config(config)
    apply_speculative_overlay(config)
    args = config.rollout.sglang_replicas.regular.sglang_args
    assert args["speculative_algorithm"] == "EAGLE3"
    assert args["speculative_draft_load_format"] == "auto"
    assert args["speculative_draft_model_path"] == "/draft"
    assert "enable_metrics" not in args


def test_null_draft_load_format_inherits_non_dummy_target():
    config = _config(sglang_args={"load_format": "auto"})
    validate_speculative_config(config)
    apply_speculative_overlay(config)
    args = config.rollout.sglang_replicas.regular.sglang_args
    assert "speculative_draft_load_format" not in args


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


def test_pd_ngram_uses_decode_only():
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


def test_reserved_and_unknown_options_raise():
    with pytest.raises(ValueError, match="must be set via speculative.rollout"):
        validate_speculative_config(
            _config(spec={"options": {"speculative_algorithm": "EAGLE"}})
        )
    with pytest.raises(ValueError, match="Unsupported speculative.rollout.options"):
        validate_speculative_config(_config(spec={"options": {"not_a_field": 1}}))
