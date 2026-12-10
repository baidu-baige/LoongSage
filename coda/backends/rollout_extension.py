"""Generic rollout extension points.

Extensions are registered by name and activated through ``rollout.extensions``:

    rollout:
      extensions: [speculative]

They are resolved in the driver process only. Rollout actors receive the
already-expanded SGLang ``ServerArgs`` and do not import ``coda.custom``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from omegaconf import OmegaConf

from coda.utils.registry import Registry


ROLLOUT_EXTENSION_REGISTRY = Registry("rollout_extension")
register_rollout_extension = ROLLOUT_EXTENSION_REGISTRY.register
get_rollout_extension = ROLLOUT_EXTENSION_REGISTRY.get


class RolloutExtension(ABC):
    """One pluggable rollout capability (serving args, validation, metrics)."""

    def __init__(self, config: Any):
        self.config = config

    @abstractmethod
    def validate(self, config: Any) -> None:
        """Raise on invalid config; runs in the driver before GPU scheduling."""

    @abstractmethod
    def server_args(self, config: Any, worker_type: str) -> dict[str, Any]:
        """Return SGLang ``ServerArgs`` overrides for this replica type."""

    def prefill_arg_prefixes(self, config: Any) -> tuple[str, ...]:
        """ServerArgs key prefixes to strip from prefill replicas."""
        return ()

    def weight_update_selector(self, config: Any) -> str:
        """Single SGLang weight-update selector: target, draft, or all."""
        return "target"

    def collect_metrics(self, config: Any) -> bool:
        """Whether this extension needs per-engine metric collection."""
        return True

    def step_metrics(
        self,
        raw: dict[str, dict],
        worker_types: dict[str, str],
    ) -> dict[str, float]:
        """Parse raw per-engine metrics into ``rollout/<extension>/...`` keys."""
        return {}


def build_rollout_extensions(config: Any) -> list[RolloutExtension]:
    """Resolve ``config.rollout.extensions`` into validated extension instances."""
    rollout_cfg = config.rollout
    names = rollout_cfg.get("extensions", [])
    if names is None:
        names = []
    if isinstance(names, str):
        names = [names]
    names = [str(name) for name in names]

    if len(set(names)) != len(names):
        raise ValueError(f"rollout.extensions contains duplicate names: {names}")

    extensions: list[RolloutExtension] = []
    for name in names:
        try:
            cls = get_rollout_extension(name)
        except KeyError as exc:
            raise ValueError(
                f"Unknown rollout extension {name!r}. "
                f"Available: {ROLLOUT_EXTENSION_REGISTRY.keys()}"
            ) from exc

        extension = cls(config)
        extension.validate(config)
        extensions.append(extension)
    return extensions


def apply_rollout_extensions(config: Any, extensions: list[RolloutExtension]) -> None:
    """Apply extension ServerArgs overrides after global/replica merging.

    Precedence is ``global < replica < extension``. Prefill replicas drop the
    extension-managed key families (e.g. ``speculative_*``) so a global value
    cannot leak into the prefill engine.
    """
    if not extensions:
        return

    for worker_type, replica_cfg in config.rollout.sglang_replicas.items():
        if replica_cfg.get("sglang_args") is None:
            replica_cfg.sglang_args = OmegaConf.create({})

        for extension in extensions:
            overrides = extension.server_args(config, worker_type) or {}
            if overrides:
                replica_cfg.sglang_args = OmegaConf.merge(
                    replica_cfg.sglang_args, overrides
                )

        if worker_type == "prefill":
            prefixes = tuple(
                prefix
                for extension in extensions
                for prefix in extension.prefill_arg_prefixes(config)
            )
            if prefixes:
                for key in list(replica_cfg.sglang_args.keys()):
                    if str(key).startswith(prefixes):
                        del replica_cfg.sglang_args[key]
