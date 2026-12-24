"""Unit tests for SGLang speculative decoding support (P1)."""

from omegaconf import OmegaConf

from coda.backends.sglang.speculative import set_draft_load_format


def _config(*, sglang_args=None, regular=None, prefill=None, decode=None):
    # Shaped like the config after SglangEngine.validate_config merged
    # rollout.sglang_args into every replica.
    base = {"load_format": "dummy", **(sglang_args or {})}
    return OmegaConf.create(
        {
            "rollout": {
                "sglang_replicas": {
                    name: {"sglang_args": {**base, **(extra or {})}}
                    for name, extra in (
                        ("regular", regular),
                        ("prefill", prefill),
                        ("decode", decode),
                    )
                },
            },
        }
    )


def _args(config, name="regular"):
    return config.rollout.sglang_replicas[name].sglang_args


def test_no_speculative_args_is_noop():
    config = _config()
    set_draft_load_format(config)
    assert "speculative_draft_load_format" not in _args(config)


def test_dummy_target_sets_draft_auto():
    config = _config(sglang_args={"speculative_algorithm": "NEXTN"})
    set_draft_load_format(config)
    assert _args(config)["speculative_draft_load_format"] == "auto"


def test_non_dummy_target_leaves_draft_unset():
    config = _config(
        sglang_args={"speculative_algorithm": "EAGLE3", "load_format": "auto"}
    )
    set_draft_load_format(config)
    assert "speculative_draft_load_format" not in _args(config)


def test_explicit_draft_load_format_is_kept():
    config = _config(
        sglang_args={
            "speculative_algorithm": "EAGLE3",
            "speculative_draft_load_format": "safetensors",
        }
    )
    set_draft_load_format(config)
    assert _args(config)["speculative_draft_load_format"] == "safetensors"


def test_replica_dummy_load_format_sets_draft_auto():
    config = _config(
        sglang_args={"speculative_algorithm": "EAGLE3", "load_format": "auto"},
        regular={"load_format": "dummy"},
    )
    set_draft_load_format(config)
    assert _args(config)["speculative_draft_load_format"] == "auto"


def test_ngram_leaves_draft_unset():
    config = _config(sglang_args={"speculative_algorithm": "ngram"})
    set_draft_load_format(config)
    assert "speculative_draft_load_format" not in _args(config)


def test_only_replicas_with_speculative_args_change():
    config = _config(decode={"speculative_algorithm": "EAGLE3"})
    set_draft_load_format(config)
    assert _args(config, "decode")["speculative_draft_load_format"] == "auto"
    assert "speculative_draft_load_format" not in _args(config, "prefill")
