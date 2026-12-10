"""Unit tests for the generic rollout extension registry."""

import pytest
from omegaconf import OmegaConf

from coda.backends.rollout_extension import (
    RolloutExtension,
    apply_rollout_extensions,
    build_rollout_extensions,
)
import coda.custom.speculative.rollout  # noqa: F401  # register "speculative"


def _config(extensions, speculative=None):
    data = {
        "rollout": {
            "extensions": extensions,
            "sglang_args": {"load_format": "dummy"},
        },
        "trainer": {},
        "algorithm": {},
        "multimodal": {"enable": False},
    }
    if speculative is not None:
        data["speculative"] = {"rollout": speculative}
    return OmegaConf.create(data)


def _valid_speculative():
    return {
        "algorithm": "eagle3",
        "draft_model_path": "/draft",
        "num_steps": 3,
        "eagle_topk": 1,
        "num_draft_tokens": 4,
    }


def test_no_extensions_by_default():
    assert build_rollout_extensions(_config([])) == []


def test_unknown_extension_raises():
    with pytest.raises(ValueError, match="Unknown rollout extension"):
        build_rollout_extensions(_config(["missing"]))


def test_duplicate_extension_raises():
    with pytest.raises(ValueError, match="duplicate"):
        build_rollout_extensions(_config(["speculative", "speculative"]))


def test_speculative_extension_builds():
    extensions = build_rollout_extensions(_config(["speculative"], _valid_speculative()))
    assert len(extensions) == 1
    assert isinstance(extensions[0], RolloutExtension)
    assert extensions[0].weight_update_selector(None) == "target"


def test_speculative_extension_validate_failure_propagates():
    bad = _valid_speculative()
    bad["draft_model_path"] = None
    with pytest.raises(ValueError, match="draft_model_path"):
        build_rollout_extensions(_config(["speculative"], bad))


class _ApplyExt:
    def server_args(self, config, worker_type):
        return {} if worker_type == "prefill" else {"speculative_algorithm": "EAGLE3"}

    def prefill_arg_prefixes(self, config):
        return ("speculative_",)


def test_apply_extensions_wins_and_prefill_strips_speculative_family():
    config = OmegaConf.create(
        {
            "rollout": {
                "sglang_replicas": {
                    "regular": {
                        "sglang_args": {"load_format": "dummy"},
                    },
                    "prefill": {
                        "sglang_args": {
                            "speculative_algorithm": "LEGACY",
                            "disaggregation_mode": "prefill",
                        },
                    },
                    "decode": {"sglang_args": {}},
                }
            }
        }
    )

    apply_rollout_extensions(config, [_ApplyExt()])

    regular = config.rollout.sglang_replicas.regular.sglang_args
    prefill = config.rollout.sglang_replicas.prefill.sglang_args
    decode = config.rollout.sglang_replicas.decode.sglang_args

    assert regular["speculative_algorithm"] == "EAGLE3"
    assert decode["speculative_algorithm"] == "EAGLE3"
    assert "speculative_algorithm" not in prefill
    assert prefill["disaggregation_mode"] == "prefill"
