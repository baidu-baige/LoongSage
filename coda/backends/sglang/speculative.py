"""Built-in SGLang speculative decoding rollout support (P1).

P1 accelerates rollout with a frozen draft model. Draft/MTP joint training is
tracked separately in #105. This module owns the built-in config validation,
ServerArgs mapping and PD coordination overlay; there is no generic extension
point. Acceptance metrics come from per-request SGLang ``meta_info`` and are
reduced by the rollout sampler.
"""

from __future__ import annotations

import logging
from typing import Any

from omegaconf import OmegaConf

logger = logging.getLogger(__name__)


_ALGORITHMS = {
    "eagle": "EAGLE",
    "eagle3": "EAGLE3",
    "nextn": "NEXTN",
    "standalone": "STANDALONE",
    "ngram": "NGRAM",
    "dflash": "DFLASH",
    "dspark": "DSPARK",
    "uno": "UNO",
}
# SGLang's startup resolution does not reject a missing draft path for these
# (it only fills one in for built-in MTP architectures).
_DRAFT_PATH_REQUIRED = {"eagle", "eagle3", "standalone"}
# speculative.rollout.<key> -> SGLang ServerArgs field.
_FIELD_MAP = {
    "draft_model_path": "speculative_draft_model_path",
    "draft_model_revision": "speculative_draft_model_revision",
    "num_steps": "speculative_num_steps",
    "eagle_topk": "speculative_eagle_topk",
    "num_draft_tokens": "speculative_num_draft_tokens",
}
_OPTION_KEYS = {"uno_lora_path"}
_RESERVED_OPTION_KEYS = set(_FIELD_MAP.values()) | {
    "speculative_algorithm",
    "speculative_draft_load_format",
}
_VALID_APPLY_TO = ("auto", "regular", "decode")


def _get(mapping: Any, key: str, default: Any = None) -> Any:
    if mapping is None:
        return default
    return mapping.get(key, default)


def _opts(config: Any) -> Any:
    return _get(_get(config, "speculative", {}), "rollout", {}) or {}


def _algorithm(config: Any) -> str:
    return str(_get(_opts(config), "algorithm", "") or "").lower()


def is_speculative_enabled(config: Any) -> bool:
    return bool(_get(_opts(config), "enable", False))


def _sglang_args(config: Any) -> Any:
    return _get(_get(config, "rollout", {}), "sglang_args", {}) or {}


def _has_legacy_speculative_args(config: Any) -> bool:
    if any(str(key).startswith("speculative_") for key in _sglang_args(config).keys()):
        return True
    replicas = _get(_get(config, "rollout", {}), "sglang_replicas", {}) or {}
    for replica_cfg in replicas.values():
        replica_args = _get(replica_cfg, "sglang_args", {}) or {}
        if any(str(key).startswith("speculative_") for key in replica_args.keys()):
            return True
    return False


def _target_worker_type(config: Any) -> str:
    apply_to = str(_get(_opts(config), "apply_to", "auto") or "auto").lower()
    if apply_to not in _VALID_APPLY_TO:
        raise ValueError(
            f"speculative.rollout.apply_to must be one of {_VALID_APPLY_TO}, got {apply_to!r}"
        )
    # SglangEngine.validate_config guarantees either regular replicas or both
    # prefill and decode, so no regular replica means PD mode.
    replicas = _get(_get(config, "rollout", {}), "sglang_replicas", {}) or {}
    is_pd = int(_get(_get(replicas, "regular", {}), "num_nodes", 0) or 0) == 0
    if apply_to == "auto":
        return "decode" if is_pd else "regular"
    if apply_to == "regular" and is_pd:
        raise ValueError(
            "speculative.rollout.apply_to=regular requires the regular replica "
            "(not PD prefill/decode)"
        )
    if apply_to == "decode" and not is_pd:
        raise ValueError(
            "speculative.rollout.apply_to=decode requires a decode replica"
        )
    return apply_to


def validate_speculative_config(config: Any) -> None:
    opts = _opts(config)
    if not _get(opts, "enable", False):
        return

    algorithm = _algorithm(config)
    if not algorithm:
        raise ValueError("speculative.rollout.algorithm is required when enable=true")
    if algorithm not in _ALGORITHMS:
        raise ValueError(
            f"Unsupported speculative algorithm {algorithm!r}. "
            f"Expected one of {sorted(_ALGORITHMS)}"
        )

    # SGLang rejects a missing draft path for dflash, and a missing
    # uno_lora_path for uno, when it resolves ServerArgs at startup.
    if algorithm in _DRAFT_PATH_REQUIRED and not _get(opts, "draft_model_path"):
        raise ValueError(
            f"speculative.rollout.draft_model_path is required for {algorithm}"
        )
    options = _get(opts, "options", {}) or {}

    for key in ("num_steps", "num_draft_tokens", "eagle_topk"):
        value = _get(opts, key)
        if value is not None and int(value) <= 0:
            raise ValueError(f"speculative.rollout.{key} must be > 0, got {value}")

    for key in options.keys():
        key = str(key)
        if key in _RESERVED_OPTION_KEYS:
            raise ValueError(f"{key} must be set via speculative.rollout, not options")
        if not key.startswith("speculative_") and key not in _OPTION_KEYS:
            raise ValueError(
                f"Unsupported speculative.rollout.options key {key!r}; "
                "use a speculative_* ServerArgs field"
            )

    if _has_legacy_speculative_args(config):
        raise ValueError(
            "rollout.sglang_args contains speculative_* fields while "
            "speculative.rollout.enable=true; remove the legacy fields"
        )

    draft_load_format = str(_get(opts, "draft_load_format") or "").lower()
    if draft_load_format == "dummy":
        raise ValueError(
            "speculative.rollout.draft_load_format=dummy randomly initializes the "
            "draft; use auto or a real weight loader"
        )

    _target_worker_type(config)


def _target_load_format(config: Any) -> Any:
    target = _target_worker_type(config)
    replicas = _get(_get(config, "rollout", {}), "sglang_replicas", {}) or {}
    replica_args = _get(_get(replicas, target, {}), "sglang_args", {}) or {}
    value = _get(replica_args, "load_format")
    if value is None:
        value = _get(_sglang_args(config), "load_format")
    return value


def _build_server_args(config: Any) -> dict[str, Any]:
    opts = _opts(config)
    algorithm = _algorithm(config)
    args: dict[str, Any] = {"speculative_algorithm": _ALGORITHMS[algorithm]}

    for src, dst in _FIELD_MAP.items():
        value = _get(opts, src)
        if value is not None:
            args[dst] = value

    draft_load_format = _get(opts, "draft_load_format")
    target_load_format = _target_load_format(config)
    if (
        algorithm != "ngram"
        and draft_load_format is None
        and target_load_format == "dummy"
    ):
        # The target uses dummy because the trainer pushes weights later.
        # The draft is not synced in P1, so it must load from its checkpoint.
        draft_load_format = "auto"
    if draft_load_format is not None:
        args["speculative_draft_load_format"] = draft_load_format

    args.update(dict(_get(opts, "options", {}) or {}))
    return args


def apply_speculative_overlay(config: Any) -> None:
    """Apply the built-in speculative ServerArgs overlay per replica.

    Precedence is ``global < replica < speculative``. In PD mode SGLang's
    EAGLE-family handoff needs the same speculative flags on prefill (to emit
    draft seed metadata/hidden states) and decode, so the full overlay is
    applied to both; ngram has no draft model and stays decode-only.
    Leftover ``speculative_*`` replica args cannot reach here: validation
    rejects them when the feature is enabled.
    """
    if not is_speculative_enabled(config):
        if _has_legacy_speculative_args(config):
            logger.warning(
                "rollout.sglang_args contains speculative_* fields while "
                "speculative.rollout.enable is false; treating them as legacy, "
                "unverified passthrough. Set speculative.rollout.enable=true instead."
            )
        return

    target = _target_worker_type(config)
    targets = {target}
    if target == "decode" and _algorithm(config) != "ngram":
        targets.add("prefill")
    overrides = _build_server_args(config)

    # SglangEngine.validate_config has already set sglang_args on every replica.
    replicas = config.rollout.sglang_replicas
    for worker_type in targets:
        replicas[worker_type].sglang_args = OmegaConf.merge(
            replicas[worker_type].sglang_args, overrides
        )
