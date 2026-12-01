"""SGLang custom weight loader that receives weights over a TransferMesh channel.

Registered with ``--custom-weight-loader`` and selected per request through the
``load_format`` of ``/update_weights_from_tensor``. The request carries no
weights, only the ``ChannelMeta`` JSON in a uint8 tensor; every TP worker
decodes it, opens (or reuses) its receiver channel and streams the weights into
``model.load_weights``. The caller wraps the request in
``/begin_weight_update`` and ``/end_weight_update``, so the quant post-processing
runs once after the stream.
"""

import base64
import dataclasses
import json
import logging
import pickle
from collections.abc import Iterable

import torch

logger = logging.getLogger(__name__)

LOADER_FQN = "coda.backends.sglang.channel_loader.load_from_channel"
META_TENSOR_NAME = "__coda_channel_meta__"


def encode_channel_meta(meta_dict: dict, tp_size: int) -> list[str]:
    """Build ``serialized_named_tensors`` for ``/update_weights_from_tensor``.

    SGLang deserializes entry ``tp_rank`` on each TP rank with its restricted
    unpickler, so this uses plain pickle (the tensor bytes travel inline)
    rather than ForkingPickler, whose shared-memory fds only resolve on the
    sender's host.
    """
    payload = torch.frombuffer(bytearray(json.dumps(meta_dict).encode()), dtype=torch.uint8)
    blob = base64.b64encode(pickle.dumps([(META_TENSOR_NAME, payload)])).decode()
    return [blob] * tp_size


def decode_channel_meta(named_tensors: Iterable[tuple[str, torch.Tensor]]) -> dict:
    tensors = dict(named_tensors)
    if set(tensors) != {META_TENSOR_NAME}:
        raise ValueError(f"expected only {META_TENSOR_NAME!r}, got {sorted(tensors)}")
    return json.loads(tensors[META_TENSOR_NAME].cpu().numpy().tobytes())


def load_from_channel(model: torch.nn.Module, named_tensors: Iterable[tuple[str, torch.Tensor]]) -> None:
    """Receive one full weight version from the TransferMesh channel into ``model``."""
    from sglang.srt.utils.network import get_local_ip_auto

    from coda.transfer_mesh import ChannelMeta, create_receiver_channel

    meta = ChannelMeta(**decode_channel_meta(named_tensors))
    meta = dataclasses.replace(meta, local_ip=get_local_ip_auto())
    try:
        channel = create_receiver_channel(meta)
        model.load_weights(channel.get_iterator())
    except BaseException:
        # SGLang does not catch loader errors: this rank's scheduler exits after the log.
        logger.exception("Failed to load weights from TransferMesh channel (meta=%s)", meta)
        raise
