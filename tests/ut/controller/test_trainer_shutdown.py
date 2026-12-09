"""Exit-time sandbox cleanup in the trainer entry point."""

from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

pytest.importorskip("megatron", reason="Megatron-Core is not installed")

from coda.controller import trainer as trainer_mod  # noqa: E402
from coda.utils.path_utils import resolve_conf_path  # noqa: E402


def _trainer(agentflow):
    trainer = trainer_mod.Trainer.__new__(trainer_mod.Trainer)
    # The shipped defaults, so a missing config key fails here rather than at exit.
    trainer.config = OmegaConf.load(resolve_conf_path("default.yaml"))
    trainer.rollout_sampler = agentflow and SimpleNamespace(agentflow=agentflow)
    return trainer


def test_delete_all_sandboxes_uses_the_default_timeout():
    timeouts = []
    _trainer(SimpleNamespace(delete_all_sandboxes=timeouts.append)).delete_all_sandboxes()

    assert timeouts == [60.0]


def test_delete_all_sandboxes_never_raises():
    def boom(timeout):
        raise RuntimeError("engine down")

    _trainer(SimpleNamespace(delete_all_sandboxes=boom)).delete_all_sandboxes()
    _trainer(None).delete_all_sandboxes()  # train-only / sft: no rollout sampler
