"""Speculative decoding joint training (P2 scaffold).

This module reserves the TrainExtension plugin for draft/MTP training. The
backend integration (MTP layers, future-offset loss, draft checkpoint/export,
selector "all", RAR) is tracked in #105 and is not implemented yet, so enabling
this extension fails fast with NotImplementedError instead of silently training
nothing.
"""

from __future__ import annotations

import logging
from typing import Any

from coda.backends.train_extension import TrainExtension, register_train_extension

logger = logging.getLogger(__name__)


def _get(mapping: Any, key: str, default: Any = None) -> Any:
    if mapping is None:
        return default
    return mapping.get(key, default)


@register_train_extension("speculative")
class SpeculativeTrainExtension(TrainExtension):
    """Draft/MTP joint-training extension (scaffold)."""

    def _opts(self, config: Any) -> Any:
        return _get(_get(config, "speculative", {}), "train", {}) or {}

    def validate(self, config: Any) -> None:
        opts = self._opts(config)
        if not _get(opts, "enable", False):
            raise ValueError(
                "trainer.extensions contains 'speculative' but "
                "speculative.train.enable is false"
            )

        rollout_exts = _get(_get(config, "rollout", {}), "extensions", []) or []
        if "speculative" not in rollout_exts:
            raise ValueError(
                "speculative.train requires rollout.extensions to contain 'speculative'"
            )

        draft_type = str(_get(opts, "draft_type", "mtp") or "mtp").lower()
        if draft_type not in ("mtp", "nextn"):
            raise NotImplementedError(
                f"speculative.train.draft_type={draft_type!r} is not implemented; "
                "only mtp/nextn are reserved for P2"
            )

        draft_mode = str(_get(opts, "draft_mode", "param_group") or "param_group").lower()
        if draft_mode != "param_group":
            raise NotImplementedError(
                f"speculative.train.draft_mode={draft_mode!r} is not implemented; "
                "only param_group is reserved for the first P2 milestone"
            )

        mtp_num_layers = int(_get(opts, "mtp_num_layers", 1) or 1)
        if mtp_num_layers <= 0:
            raise ValueError("speculative.train.mtp_num_layers must be > 0")

        trainer = _get(config, "trainer", {}) or {}
        if _get(trainer, "forward_only", False):
            raise ValueError("speculative.train cannot be used with trainer.forward_only=true")
        if _get(trainer, "use_rollout_routing_replay", False):
            logger.warning(
                "speculative.train with R3 is unverified; validate per-token routing first"
            )
        if _get(trainer, "qat", False):
            logger.warning(
                "speculative.train with QAT is unverified; validate draft quantization first"
            )

        if _get(_get(config, "multimodal", {}), "enable", False):
            raise ValueError("speculative.train does not support multimodal yet")

        score_centering = _get(_get(config, "algorithm", {}), "score_centering", {}) or {}
        if _get(score_centering, "enable", False):
            raise ValueError("speculative.train is incompatible with score centering")

        raise NotImplementedError(
            "P2 draft/MTP training backend is not implemented yet. "
            "This PR is a scaffolding step for #105: MTP loss, draft checkpoint/export, "
            "selector 'all', and RAR are still missing. Remove trainer.extensions "
            "until the backend lands."
        )

    # The hooks below document the intended contract. They are not reached while
    # validate() raises above.
    def configure_model_config(self, config: Any, model_config: Any) -> None:
        layers = int(_get(self._opts(config), "mtp_num_layers", 1) or 1)
        if hasattr(model_config, "mtp_num_layers"):
            model_config.mtp_num_layers = layers
        else:
            logger.warning("Model config has no mtp_num_layers field; MTP not enabled")

    def build(self, model: Any, config: Any) -> None:
        logger.warning("SpeculativeTrainExtension.build is a P2 scaffold no-op")

    def loss(self, batch: Any, outputs: Any, ctx: Any) -> Any:
        return None

    def export_hf_weights(self, model: Any, selector: str = "target"):
        return []

    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, state: dict) -> None:
        pass

    def collect_metrics(self, config: Any) -> bool:
        return bool(_get(_get(self._opts(config), "metrics", {}), "enabled", True))

    def step_metrics(self) -> dict[str, float]:
        return {}
