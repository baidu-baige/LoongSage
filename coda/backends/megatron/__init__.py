"""
Megatron backend: model loading, checkpoint, distributed init, train workers,
and weight transfer.
"""
from importlib.util import find_spec

import torch

# The adaptor must register before MCore caches its backend imports.
_is_ascend = torch.version.cuda is None and find_spec("torch_npu") is not None
if _is_ascend:
    from coda.platforms.ascend.megatron import init_megatron_adaptor

    init_megatron_adaptor()

from coda.backends.megatron.megatron_train_worker import MegatronTrainWorker
from coda.backends.megatron.megatron_actor_worker import MegatronActorWorker
from coda.backends.megatron.megatron_critic_worker import MegatronCriticWorker

if _is_ascend:
    from coda.platforms.ascend.megatron import install_worker_compat

    install_worker_compat()

__all__ = ["MegatronTrainWorker", "MegatronActorWorker", "MegatronCriticWorker"]
