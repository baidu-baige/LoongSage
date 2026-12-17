"""Built-in SGLang speculative decoding rollout support (P1).

P1 accelerates rollout with a frozen draft model. Draft/MTP joint training is
tracked separately in #105. This module owns the built-in config validation,
ServerArgs mapping, PD coordination overlay, weight selector, and metrics
parsing; there is no generic extension point.
"""

from __future__ import annotations

import logging
import re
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
_DRAFT_PATH_REQUIRED = {"eagle", "eagle3", "standalone", "dflash", "dspark"}
_OPTION_KEYS = {"uno_lora_path"}
_RESERVED_OPTION_KEYS = {
    "speculative_algorithm",
    "speculative_draft_model_path",
    "speculative_draft_model_revision",
    "speculative_draft_load_format",
    "speculative_num_steps",
    "speculative_eagle_topk",
    "speculative_num_draft_tokens",
}
_VALID_APPLY_TO = ("auto", "regular", "decode")
_METRIC_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eE]+)")
_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="([^"]*)"')

_legacy_warned = False


def _get(mapping: Any, key: str, default: Any = None) -> Any:
    if mapping is None:
        return default
    return mapping.get(key, default)


def _opts(config: Any) -> Any:
    return _get(_get(config, "speculative", {}), "rollout", {}) or {}


def is_speculative_enabled(config: Any) -> bool:
    return bool(_get(_opts(config), "enable", False))


def speculative_metrics_enabled(config: Any) -> bool:
    if not is_speculative_enabled(config):
        return False
    return bool(_get(_get(_opts(config), "metrics", {}), "enabled", True))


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


def _warn_legacy_once(config: Any) -> None:
    global _legacy_warned
    if _legacy_warned or not _has_legacy_speculative_args(config):
        return
    logger.warning(
        "rollout.sglang_args contains speculative_* fields while "
        "speculative.rollout.enable is false; treating them as legacy, "
        "unverified passthrough. Set speculative.rollout.enable=true instead."
    )
    _legacy_warned = True


def _replica_roles(config: Any) -> tuple[int, int, int]:
    replicas = _get(_get(config, "rollout", {}), "sglang_replicas", {}) or {}
    regular = int(_get(_get(replicas, "regular", {}), "num_nodes", 0) or 0)
    prefill = int(_get(_get(replicas, "prefill", {}), "num_nodes", 0) or 0)
    decode = int(_get(_get(replicas, "decode", {}), "num_nodes", 0) or 0)
    return regular, prefill, decode


def _target_worker_type(config: Any) -> str:
    apply_to = str(_get(_opts(config), "apply_to", "auto") or "auto").lower()
    if apply_to not in _VALID_APPLY_TO:
        raise ValueError(
            f"speculative.rollout.apply_to must be one of {_VALID_APPLY_TO}, got {apply_to!r}"
        )
    regular, prefill, decode = _replica_roles(config)
    is_pd = regular == 0 and prefill > 0 and decode > 0
    if apply_to == "auto":
        return "decode" if is_pd else "regular"
    if apply_to == "regular":
        if is_pd or regular == 0:
            raise ValueError(
                "speculative.rollout.apply_to=regular requires the regular replica "
                "(not PD prefill/decode)"
            )
        return "regular"
    if decode == 0:
        raise ValueError(
            "speculative.rollout.apply_to=decode requires a decode replica"
        )
    return "decode"


def _validate_server_args(args: dict[str, Any]) -> None:
    """Fail fast on unknown SGLang ServerArgs fields (driver-side)."""
    try:
        import dataclasses

        from sglang.srt.server_args import ServerArgs
    except Exception:
        return
    if dataclasses.is_dataclass(ServerArgs):
        known = {field.name for field in dataclasses.fields(ServerArgs)}
    else:
        try:
            import msgspec

            known = {field.name for field in msgspec.structs.fields(ServerArgs)}
        except Exception:
            return
    unknown = sorted(set(args) - known)
    if unknown:
        raise ValueError(f"Unknown SGLang ServerArgs fields: {unknown}")


def validate_speculative_config(config: Any) -> None:
    opts = _opts(config)
    if not _get(opts, "enable", False):
        _warn_legacy_once(config)
        return

    algorithm = str(_get(opts, "algorithm", "") or "").lower()
    if not algorithm:
        raise ValueError("speculative.rollout.algorithm is required when enable=true")
    if algorithm not in _ALGORITHMS:
        raise ValueError(
            f"Unsupported speculative algorithm {algorithm!r}. "
            f"Expected one of {sorted(_ALGORITHMS)}"
        )

    draft_path = _get(opts, "draft_model_path")
    options = _get(opts, "options", {}) or {}
    if algorithm in _DRAFT_PATH_REQUIRED and not draft_path:
        raise ValueError(
            f"speculative.rollout.draft_model_path is required for {algorithm}"
        )
    if algorithm == "nextn" and not draft_path:
        logger.warning(
            "nextn without draft_model_path requires MTP weights in the "
            "target checkpoint"
        )
    if algorithm == "uno" and not _get(options, "uno_lora_path"):
        raise ValueError(
            "speculative.rollout.options.uno_lora_path is required for uno"
        )

    for key in ("num_steps", "num_draft_tokens", "eagle_topk"):
        value = _get(opts, key)
        if value is not None and int(value) <= 0:
            raise ValueError(f"speculative.rollout.{key} must be > 0, got {value}")
    if algorithm in ("eagle", "eagle3") and _get(opts, "eagle_topk") is None:
        logger.warning(
            "speculative.rollout.eagle_topk is unset for %s; SGLang defaults apply",
            algorithm,
        )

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

    allow = bool(_get(opts, "allow_unverified_combinations", False))
    trainer = _get(config, "trainer", {}) or {}
    if _get(trainer, "use_rollout_routing_replay", False) and not allow:
        raise ValueError(
            "speculative decoding with trainer.use_rollout_routing_replay is "
            "unverified; set speculative.rollout.allow_unverified_combinations=true "
            "to opt in"
        )
    if _get(_get(config, "multimodal", {}), "enable", False) and not allow:
        raise ValueError(
            "speculative decoding with multimodal is unverified; set "
            "speculative.rollout.allow_unverified_combinations=true to opt in"
        )
    if _get(trainer, "qat", False):
        logger.warning(
            "speculative decoding with QAT is enabled; verify draft "
            "quantization compatibility"
        )
    if _get(trainer, "use_rollout_log_probs", False):
        logger.warning(
            "speculative decoding with trainer.use_rollout_log_probs is enabled; "
            "verify logprob consistency"
        )

    score_centering = _get(_get(config, "algorithm", {}), "score_centering", {}) or {}
    if _get(score_centering, "enable", False):
        raise ValueError("speculative decoding is incompatible with score centering")

    train_cfg = _get(_get(config, "speculative", {}), "train", {}) or {}
    if _get(train_cfg, "enable", False):
        logger.warning("speculative.train is owned by #105 and ignored by P1")

    _target_worker_type(config)
    _validate_server_args(_build_server_args(config))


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
    algorithm = str(_get(opts, "algorithm", "") or "").lower()
    args: dict[str, Any] = {"speculative_algorithm": _ALGORITHMS[algorithm]}

    mapping = {
        "draft_model_path": "speculative_draft_model_path",
        "draft_model_revision": "speculative_draft_model_revision",
        "num_steps": "speculative_num_steps",
        "eagle_topk": "speculative_eagle_topk",
        "num_draft_tokens": "speculative_num_draft_tokens",
    }
    for src, dst in mapping.items():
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

    if _get(_get(opts, "metrics", {}), "enabled", True):
        args["enable_metrics"] = True

    args.update(dict(_get(opts, "options", {}) or {}))
    return args


def apply_speculative_overlay(config: Any) -> None:
    """Apply the built-in speculative ServerArgs overlay per replica.

    Precedence is ``global < replica < speculative``. In PD mode SGLang's
    EAGLE-family handoff needs the same speculative flags on prefill (to emit
    draft seed metadata/hidden states) and decode, so the coordination flags
    are mirrored to prefill; acceleration and metrics remain decode-only.
    """
    if not is_speculative_enabled(config):
        _warn_legacy_once(config)
        return

    target = _target_worker_type(config)
    targets = {target}
    algorithm = str(_get(_opts(config), "algorithm", "") or "").lower()
    if target == "decode" and algorithm != "ngram":
        targets.add("prefill")
    overrides = _build_server_args(config)

    for worker_type, replica_cfg in config.rollout.sglang_replicas.items():
        if replica_cfg.get("sglang_args") is None:
            replica_cfg.sglang_args = OmegaConf.create({})

        for key in list(replica_cfg.sglang_args.keys()):
            if str(key).startswith("speculative_"):
                del replica_cfg.sglang_args[key]

        if worker_type in targets and overrides:
            replica_cfg.sglang_args = OmegaConf.merge(
                replica_cfg.sglang_args, overrides
            )


def speculative_weight_update_selector(config: Any) -> str:
    """P1 updates the target only; P2 (#105) switches this to 'all'."""
    return "target"


class SpeculativeMetricsParser:
    """Parse raw SGLang metrics into ``rollout/speculative/*`` values.

    SGLang exports ``sglang:spec_verify_calls_total`` as a counter and
    ``sglang:spec_accept_length`` / ``sglang:spec_accept_rate`` as per-engine
    gauges refreshed on its reporting interval. Each gauge is paired with its
    series' counter delta and weighted by that delta rather than averaged.
    """

    def __init__(self) -> None:
        self._prev_counters: dict[str, dict[tuple[str, str], float]] = {}

    def parse(self, raw: dict[str, dict]) -> dict[str, float]:
        per_engine: dict[str, list[tuple[str, dict[str, float]]]] = {}
        for engine_key, entry in raw.items():
            worker_type = entry.get("worker_type", "regular")
            if worker_type == "prefill":
                continue
            metrics = entry.get("metrics", {}) or {}
            groups = self._collect_groups(metrics)
            if groups:
                per_engine[engine_key] = groups

        if not per_engine:
            return {}

        verify_total = 0.0
        accept_length_weighted = 0.0
        accept_length_weight = 0.0
        accept_rate_weighted = 0.0
        accept_rate_weight = 0.0
        per_type: dict[str, dict[str, float]] = {}

        for engine_key, groups in per_engine.items():
            worker_type = raw[engine_key].get("worker_type", "regular")
            prev = self._prev_counters.setdefault(engine_key, {})
            for series_key, samples in groups:
                verify_sample = samples.get("counter_verify")
                verify = self._counter_delta(
                    prev, series_key, "counter_verify", verify_sample
                )
                verify_total += verify

                if verify_sample is None:
                    weight = 1.0
                else:
                    weight = verify
                if weight <= 0:
                    continue

                accept_length = samples.get("gauge_accept_length")
                if accept_length is not None:
                    accept_length_weighted += accept_length * weight
                    accept_length_weight += weight

                accept_rate = samples.get("gauge_accept_rate")
                if accept_rate is not None:
                    accept_rate_weighted += accept_rate * weight
                    accept_rate_weight += weight

                bucket = per_type.setdefault(
                    worker_type, {"length": 0.0, "weight": 0.0}
                )
                if accept_length is not None:
                    bucket["length"] += accept_length * weight
                    bucket["weight"] += weight

        metrics: dict[str, float] = {}
        if verify_total > 0:
            metrics["rollout/speculative/verify_count"] = verify_total
        if accept_length_weight > 0:
            metrics["rollout/speculative/accept_length"] = (
                accept_length_weighted / accept_length_weight
            )
        if accept_rate_weight > 0:
            metrics["rollout/speculative/accept_rate"] = (
                accept_rate_weighted / accept_rate_weight
            )

        for worker_type, bucket in per_type.items():
            if bucket["weight"] > 0:
                metrics[f"rollout/speculative/accept_length/{worker_type}"] = (
                    bucket["length"] / bucket["weight"]
                )
        return metrics

    @staticmethod
    def _counter_delta(
        prev: dict[tuple[str, str], float],
        series_key: str,
        name: str,
        current: float | None,
    ) -> float:
        if current is None:
            return 0.0
        key = (series_key, name)
        previous = prev.get(key)
        value = current if previous is None or current < previous else current - previous
        prev[key] = current
        return value

    @classmethod
    def _collect_groups(
        cls, metrics: dict[str, Any]
    ) -> list[tuple[str, dict[str, float]]]:
        prom_groups = cls._collect_prometheus_groups(metrics.get("prometheus"))
        info_groups = cls._collect_server_info_groups(metrics.get("server_info"))
        if not prom_groups:
            return info_groups

        merged = {key: dict(samples) for key, samples in prom_groups}
        prom_has_counter = any("counter_verify" in s for s in merged.values())
        for key, samples in info_groups:
            target = merged.setdefault(key, {})
            for kind, value in samples.items():
                if kind == "counter_verify":
                    if not prom_has_counter and "counter_verify" not in target:
                        target[kind] = target.get(kind, 0.0) + value
                elif kind not in target:
                    target[kind] = value
        return list(merged.items())

    @classmethod
    def _collect_prometheus_groups(
        cls, prometheus: Any
    ) -> list[tuple[str, dict[str, float]]]:
        if not prometheus:
            return []
        grouped: dict[tuple[tuple[str, str], ...], dict[str, float]] = {}
        for line in str(prometheus).splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            match = _METRIC_RE.match(line)
            if not match:
                continue
            name, labels, raw_value = match.group(1), match.group(2) or "", match.group(3)
            kind = cls._classify(name)
            if not kind:
                continue
            try:
                value = float(raw_value)
            except ValueError:
                continue
            label_key = tuple(sorted(_LABEL_RE.findall(labels)))
            series = grouped.setdefault(label_key, {})
            if kind == "counter_verify":
                series[kind] = series.get(kind, 0.0) + value
            else:
                series[kind] = value
        return [
            (f"s{index}", samples)
            for index, (_, samples) in enumerate(sorted(grouped.items()))
            if samples
        ]

    @classmethod
    def _collect_server_info_groups(
        cls, server_info: Any
    ) -> list[tuple[str, dict[str, float]]]:
        groups: list[dict[str, float]] = []

        def walk(node: Any) -> None:
            if isinstance(node, dict):
                direct: dict[str, float] = {}
                for key, value in node.items():
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        kind = cls._classify(str(key))
                        if not kind:
                            continue
                        if kind == "counter_verify":
                            direct[kind] = direct.get(kind, 0.0) + float(value)
                        elif kind not in direct:
                            direct[kind] = float(value)
                if direct:
                    groups.append(direct)
                for value in node.values():
                    if isinstance(value, (dict, list, tuple)):
                        walk(value)
            elif isinstance(node, (list, tuple)):
                for value in node:
                    walk(value)

        walk(server_info)
        return [(f"s{index}", samples) for index, samples in enumerate(groups)]

    @staticmethod
    def _classify(name: str) -> str | None:
        metric = name.rsplit(":", 1)[-1].lower()
        if metric.endswith("spec_accept_length"):
            return "gauge_accept_length"
        if metric.endswith("spec_accept_rate"):
            return "gauge_accept_rate"
        if metric.endswith("spec_verify_calls_total") or metric.endswith(
            "spec_verify_ct"
        ):
            return "counter_verify"
        return None
