"""Generic training extension points (P2 scaffold).

Training extensions are registered by name and activated through
``trainer.extensions``. They are resolved in each TrainWorker process, which
already imports ``coda.custom`` for the algorithm registries.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from coda.utils.registry import Registry


TRAIN_EXTENSION_REGISTRY = Registry("train_extension")
register_train_extension = TRAIN_EXTENSION_REGISTRY.register
get_train_extension = TRAIN_EXTENSION_REGISTRY.get


class TrainExtension(ABC):
    """One pluggable training-side capability (draft model/loss/export/state)."""

    def __init__(self, config: Any):
        self.config = config

    @abstractmethod
    def validate(self, config: Any) -> None:
        """Raise on invalid config; runs in the driver and in the train worker."""

    def configure_model_config(self, config: Any, model_config: Any) -> None:
        """Adjust the builder-backed model config before ``bridge.get_model``."""

    def build(self, model: Any, config: Any) -> None:
        """Attach draft modules/params before the optimizer is built."""

    def loss(self, batch: Any, outputs: Any, ctx: Any) -> Any:
        """Return an extra loss to add to the main objective, or None."""
        return None

    def export_hf_weights(self, model: Any, selector: str = "target"):
        """Return extra HF tensors for this weight-update selector."""
        return []

    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, state: dict) -> None:
        pass

    def collect_metrics(self, config: Any) -> bool:
        return True

    def step_metrics(self) -> dict[str, float]:
        return {}


def build_train_extensions(config: Any) -> list[TrainExtension]:
    """Resolve ``config.trainer.extensions`` into validated extension instances."""
    trainer_cfg = config.get("trainer", {}) or {}
    names = trainer_cfg.get("extensions", [])
    if names is None:
        names = []
    if isinstance(names, str):
        names = [names]
    names = [str(name) for name in names]

    if len(set(names)) != len(names):
        raise ValueError(f"trainer.extensions contains duplicate names: {names}")

    extensions: list[TrainExtension] = []
    for name in names:
        try:
            cls = get_train_extension(name)
        except KeyError as exc:
            raise ValueError(
                f"Unknown train extension {name!r}. "
                f"Available: {TRAIN_EXTENSION_REGISTRY.keys()}"
            ) from exc

        extension = cls(config)
        extension.validate(config)
        extensions.append(extension)
    return extensions
