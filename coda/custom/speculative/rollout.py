"""Speculative decoding as a rollout extension (P1: serving only).

Activates SGLang speculative decoding through ``rollout.extensions:
[speculative]``. The extension translates ``speculative.rollout`` into
``ServerArgs`` overrides, validates incompatible combinations, and parses
acceptance metrics. Draft weights stay frozen; joint training is #105.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from coda.backends.rollout_extension import RolloutExtension, register_rollout_extension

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

_METRIC_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([-+0-9.eE]+)")


def _get(mapping: Any, key: str, default: Any = None) -> Any:
    if mapping is None:
        return default
    return mapping.get(key, default)


@register_rollout_extension("speculative")
class SpeculativeRolloutExtension(RolloutExtension):
    """Serving-side speculative decoding: config, validation, metrics."""

    def __init__(self, config: Any):
        super().__init__(config)
        self._prev_counters: dict[str, dict[str, float]] = {}

    # ------------------------------------------------------------------
    # Config helpers
    # ------------------------------------------------------------------

    def _opts(self, config: Any) -> Any:
        return _get(_get(config, "speculative", {}), "rollout", {}) or {}

    def _algorithm(self, opts: Any) -> str:
        return str(_get(opts, "algorithm", "") or "").lower()

    def _has_legacy_speculative_args(self, config: Any) -> bool:
        sglang_args = _get(_get(config, "rollout", {}), "sglang_args", {}) or {}
        return any(str(key).startswith("speculative_") for key in sglang_args.keys())

    def _allow_unverified(self, opts: Any) -> bool:
        return bool(_get(opts, "allow_unverified_combinations", False))

    # ------------------------------------------------------------------
    # RolloutExtension hooks
    # ------------------------------------------------------------------

    def validate(self, config: Any) -> None:
        opts = self._opts(config)
        if not opts:
            raise ValueError(
                "rollout.extensions contains 'speculative' but speculative.rollout is missing"
            )

        algorithm = self._algorithm(opts)
        if not algorithm:
            raise ValueError("speculative.rollout.algorithm is required")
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
                raise ValueError(
                    f"{key} must be set via speculative.rollout, not options"
                )
            if not key.startswith("speculative_") and key not in _OPTION_KEYS:
                raise ValueError(
                    f"Unsupported speculative.rollout.options key {key!r}; "
                    "use a speculative_* ServerArgs field"
                )

        if self._has_legacy_speculative_args(config):
            raise ValueError(
                "rollout.sglang_args contains speculative_* fields while the "
                "speculative extension is active; remove the legacy fields"
            )

        load_format = _get(_get(_get(config, "rollout", {}), "sglang_args", {}), "load_format")
        if load_format == "dummy" and algorithm in _DRAFT_PATH_REQUIRED and not draft_path:
            raise ValueError(
                "load_format=dummy makes the draft randomly initialized; "
                "set speculative.rollout.draft_model_path or use load_format=auto"
            )

        allow = self._allow_unverified(opts)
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
            raise ValueError(
                "speculative decoding is incompatible with score centering"
            )

        train_cfg = _get(_get(config, "speculative", {}), "train", {}) or {}
        if _get(train_cfg, "enable", False):
            logger.warning(
                "speculative.train is owned by #105 and ignored by P1"
            )

        self._validate_server_args(self.server_args(config, "regular"))

    @staticmethod
    def _validate_server_args(args: dict[str, Any]) -> None:
        """Fail fast on unknown SGLang ServerArgs fields (driver-side)."""
        try:
            import msgspec
            from sglang.srt.server_args import ServerArgs
        except Exception:
            return
        known = {field.name for field in msgspec.structs.fields(ServerArgs)}
        unknown = sorted(set(args) - known)
        if unknown:
            raise ValueError(f"Unknown SGLang ServerArgs fields: {unknown}")

    def server_args(self, config: Any, worker_type: str) -> dict[str, Any]:
        if worker_type == "prefill":
            return {}

        opts = self._opts(config)
        algorithm = self._algorithm(opts)
        args: dict[str, Any] = {
            "speculative_algorithm": _ALGORITHMS[algorithm],
        }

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
        target_load_format = _get(
            _get(_get(config, "rollout", {}), "sglang_args", {}), "load_format"
        )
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

    def prefill_arg_prefixes(self, config: Any) -> tuple[str, ...]:
        return ("speculative_",)

    def weight_update_selector(self, config: Any) -> str:
        # P1 updates the target only. P2 (#105) switches this to "all".
        return "target"

    def collect_metrics(self, config: Any) -> bool:
        return bool(_get(_get(self._opts(config), "metrics", {}), "enabled", True))

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    def step_metrics(
        self,
        raw: dict[str, dict],
        worker_types: dict[str, str],
    ) -> dict[str, float]:
        per_engine: dict[str, dict[str, float]] = {}

        for engine_key, entry in raw.items():
            worker_type = entry.get("worker_type", "regular")
            if worker_type == "prefill":
                continue
            metrics = entry.get("metrics", {}) or {}
            samples = self._collect_samples(metrics)
            if samples:
                per_engine[engine_key] = samples

        if not per_engine:
            return {}

        verify_total = 0.0
        draft_total = 0.0
        accepted_total = 0.0
        accept_length_weighted = 0.0
        accept_length_weight = 0.0
        accept_rate_weighted = 0.0
        accept_rate_weight = 0.0
        per_type: dict[str, dict[str, float]] = {}

        for engine_key, samples in per_engine.items():
            worker_type = raw[engine_key].get("worker_type", "regular")
            prev = self._prev_counters.setdefault(engine_key, {})

            def delta(name: str) -> float:
                current = samples.get(name)
                if current is None:
                    return 0.0
                previous = prev.get(name)
                value = current if previous is None or current < previous else current - previous
                prev[name] = current
                return value

            verify = delta("counter_verify")
            draft = delta("counter_draft")
            accepted = delta("counter_accepted")
            verify_total += verify
            draft_total += draft
            accepted_total += accepted

            accept_length = samples.get("gauge_accept_length")
            if accept_length is not None:
                weight = verify if verify > 0 else 1.0
                accept_length_weighted += accept_length * weight
                accept_length_weight += weight

            accept_rate = samples.get("gauge_accept_rate")
            if accept_rate is not None:
                weight = draft if draft > 0 else (verify if verify > 0 else 1.0)
                accept_rate_weighted += accept_rate * weight
                accept_rate_weight += weight

            bucket = per_type.setdefault(worker_type, {"verify": 0.0, "length": 0.0, "weight": 0.0})
            bucket["verify"] += verify
            if accept_length is not None:
                bucket["length"] += accept_length * (verify if verify > 0 else 1.0)
                bucket["weight"] += verify if verify > 0 else 1.0

        metrics: dict[str, float] = {}
        if verify_total > 0:
            metrics["rollout/speculative/verify_count"] = verify_total
        if draft_total > 0:
            metrics["rollout/speculative/draft_count"] = draft_total
        if accept_length_weight > 0:
            metrics["rollout/speculative/accept_length"] = (
                accept_length_weighted / accept_length_weight
            )
        if draft_total > 0 and accepted_total > 0:
            metrics["rollout/speculative/accept_rate"] = accepted_total / draft_total
        elif accept_rate_weight > 0:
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
    def _collect_samples(metrics: dict[str, Any]) -> dict[str, float]:
        samples: dict[str, float] = {}

        prometheus = metrics.get("prometheus")
        if prometheus:
            for line in prometheus.splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                match = _METRIC_RE.match(line)
                if not match:
                    continue
                name, raw_value = match.group(1), match.group(2)
                if "spec" not in name.lower():
                    continue
                try:
                    value = float(raw_value)
                except ValueError:
                    continue
                kind = SpeculativeRolloutExtension._classify(name)
                if kind:
                    if kind.startswith("counter_"):
                        samples[kind] = samples.get(kind, 0.0) + value
                    else:
                        samples[kind] = value

        if not samples:
            server_info = metrics.get("server_info")
            for name, value in SpeculativeRolloutExtension._flatten_numbers(server_info):
                if "spec" not in name.lower():
                    continue
                kind = SpeculativeRolloutExtension._classify(name)
                if kind:
                    if kind.startswith("counter_"):
                        samples[kind] = samples.get(kind, 0.0) + value
                    else:
                        samples[kind] = value

        return samples

    @staticmethod
    def _classify(name: str) -> str | None:
        lowered = name.lower()
        if "accept_length" in lowered:
            return "gauge_accept_length"
        if "accept_rate" in lowered:
            return "gauge_accept_rate"
        if "accepted" in lowered:
            return "counter_accepted"
        if "verify" in lowered:
            return "counter_verify"
        if "draft" in lowered:
            return "counter_draft"
        return None

    @staticmethod
    def _flatten_numbers(obj: Any, prefix: str = ""):
        if isinstance(obj, dict):
            for key, value in obj.items():
                name = f"{prefix}.{key}" if prefix else str(key)
                yield from SpeculativeRolloutExtension._flatten_numbers(value, name)
        elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
            yield prefix, float(obj)
