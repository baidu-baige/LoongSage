"""Unit tests for the speculative decoding rollout extension."""

import pytest
from omegaconf import OmegaConf

from coda.custom.speculative.rollout import SpeculativeRolloutExtension


def _config(**overrides):
    data = {
        "rollout": {
            "extensions": ["speculative"],
            "sglang_args": {"load_format": "dummy"},
        },
        "speculative": {
            "rollout": {
                "algorithm": "eagle3",
                "draft_model_path": "/draft",
                "num_steps": 3,
                "eagle_topk": 1,
                "num_draft_tokens": 4,
            }
        },
        "trainer": {},
        "algorithm": {},
        "multimodal": {"enable": False},
    }
    speculative = overrides.pop("speculative", None)
    if speculative is not None:
        data["speculative"]["rollout"].update(speculative)
    rollout = overrides.pop("rollout", None)
    if rollout is not None:
        data["rollout"].update(rollout)
    data.update(overrides)
    return OmegaConf.create(data)


def test_valid_config_passes():
    ext = SpeculativeRolloutExtension(_config())
    ext.validate(_config())


def test_missing_draft_path_raises():
    config = _config(speculative={"draft_model_path": None})
    with pytest.raises(ValueError, match="draft_model_path"):
        SpeculativeRolloutExtension(config).validate(config)


def test_nextn_without_draft_path_is_allowed():
    config = _config(speculative={"algorithm": "nextn", "draft_model_path": None})
    SpeculativeRolloutExtension(config).validate(config)


def test_dummy_target_load_forces_draft_auto():
    config = _config()
    args = SpeculativeRolloutExtension(config).server_args(config, "regular")
    assert args["speculative_algorithm"] == "EAGLE3"
    assert args["speculative_draft_load_format"] == "auto"
    assert args["speculative_draft_model_path"] == "/draft"
    assert args["enable_metrics"] is True


def test_explicit_draft_load_format_is_kept():
    config = _config(speculative={"draft_load_format": "safetensors"})
    args = SpeculativeRolloutExtension(config).server_args(config, "regular")
    assert args["speculative_draft_load_format"] == "safetensors"


def test_prefill_gets_no_speculative_args_and_strips_prefixes():
    config = _config()
    ext = SpeculativeRolloutExtension(config)
    assert ext.server_args(config, "prefill") == {}
    assert ext.prefill_arg_prefixes(config) == ("speculative_",)


def test_legacy_sglang_args_conflict_raises():
    config = _config(
        rollout={
            "sglang_args": {
                "load_format": "dummy",
                "speculative_algorithm": "EAGLE3",
            }
        }
    )
    with pytest.raises(ValueError, match="legacy fields"):
        SpeculativeRolloutExtension(config).validate(config)


def test_r3_requires_explicit_opt_in():
    config = _config(trainer={"use_rollout_routing_replay": True})
    with pytest.raises(ValueError, match="unverified"):
        SpeculativeRolloutExtension(config).validate(config)

    config = _config(
        trainer={"use_rollout_routing_replay": True},
        speculative={"allow_unverified_combinations": True},
    )
    SpeculativeRolloutExtension(config).validate(config)


def test_multimodal_requires_explicit_opt_in():
    config = _config(multimodal={"enable": True})
    with pytest.raises(ValueError, match="unverified"):
        SpeculativeRolloutExtension(config).validate(config)


def test_unsupported_option_key_raises():
    config = _config(speculative={"options": {"not_a_server_arg": 1}})
    with pytest.raises(ValueError, match="Unsupported speculative.rollout.options"):
        SpeculativeRolloutExtension(config).validate(config)


def test_metrics_use_counter_deltas_and_ignore_prefill():
    config = _config()
    ext = SpeculativeRolloutExtension(config)

    def raw(verify, draft, accepted, length):
        return {
            "decode:0": {
                "worker_type": "decode",
                "metrics": {
                    "prometheus": "\n".join(
                        [
                            f"sglang:spec_verify_calls_total {verify}",
                            f"sglang:spec_draft_tokens_total {draft}",
                            f"sglang:spec_accepted_tokens_total {accepted}",
                            f"sglang:spec_accept_length {length}",
                        ]
                    )
                },
            },
            "prefill:1": {
                "worker_type": "prefill",
                "metrics": {
                    "prometheus": "sglang:spec_verify_calls_total 999999"
                },
            },
        }

    first = ext.step_metrics(raw(10, 40, 30, 3.0), {})
    assert first["rollout/speculative/verify_count"] == 10
    assert first["rollout/speculative/draft_count"] == 40
    assert first["rollout/speculative/accept_rate"] == pytest.approx(0.75)
    assert first["rollout/speculative/accept_length"] == pytest.approx(3.0)

    second = ext.step_metrics(raw(20, 80, 60, 3.0), {})
    assert second["rollout/speculative/verify_count"] == 10
    assert second["rollout/speculative/draft_count"] == 40
    assert second["rollout/speculative/accept_rate"] == pytest.approx(0.75)


def test_no_metrics_returns_empty():
    ext = SpeculativeRolloutExtension(_config())
    assert ext.step_metrics({}, {}) == {}


def test_reserved_option_key_raises():
    config = _config(speculative={"options": {"speculative_algorithm": "EAGLE"}})
    with pytest.raises(ValueError, match="must be set via speculative.rollout"):
        SpeculativeRolloutExtension(config).validate(config)


def test_collect_metrics_respects_enabled_flag():
    config = _config(speculative={"metrics": {"enabled": False}})
    assert SpeculativeRolloutExtension(config).collect_metrics(config) is False
