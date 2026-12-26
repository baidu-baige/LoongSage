"""Shared type aliases for the CODA framework."""

from __future__ import annotations

from enum import Enum
import types
from typing import Any, Optional, Union, get_args, get_origin

import torch


class ModalityKind(str, Enum):
    """Input modality of a multimodal sample."""

    IMAGE = "image"
    VIDEO = "video"  # Interface reserved; no processing logic yet.
    AUDIO = "audio"  # Interface reserved; no processing logic yet.


# Placeholder written in dataset prompt text where a modality item goes.
MODALITY_PLACEHOLDER: dict[ModalityKind, str] = {
    ModalityKind.IMAGE: "<image>",
    ModalityKind.VIDEO: "<video>",
    ModalityKind.AUDIO: "<audio>",
}

# A dict-based batch produced along the rollout -> training path.
# In Megatron backend, several fields are converted to torch.Tensor lists on GPU
# before being consumed by data iterators
# (see coda.backends.megatron.data.get_rollout_data).
#
# Required fields (one entry per Segment row):
#   tokens          : list[torch.Tensor]   – token ids per Segment (variable length)
#   loss_masks      : list[torch.Tensor]   – final per-token train mask
#   response_lengths: list[int]            – number of response tokens per Segment
#   total_lengths   : list[int]            – total sequence length per Segment
#   prompt_id       : list[str]            – prompt group key for advantage norm,
#                                             replicated across a trajectory's Segments
#   dp_local_traj_idx: list[int]          – index of each Segment's parent
#                                             trajectory, local to the DP shard
#                                             (contiguous, 0-based; not a global
#                                             trajectory identity), used to
#                                             re-aggregate Segments into their
#                                             trajectory for advantage and
#                                             mini-batch cutting
#   rewards         : list[float]          – scalar trajectory reward, replicated per Segment
#
# Filled after advantage computation:
#   advantages      : list[torch.Tensor]   – per-token advantage
#   old_log_probs   : list[torch.Tensor]   – log-probs from the behaviour policy
#
# Filled after M2PO computation:
#   raw_loss_masks : list[torch.Tensor] – train mask before M2PO filtering
#   loss_masks     : list[torch.Tensor] – M2PO-updated final train mask
#   m2po_metrics   : dict[str, float]   – M2PO masking metrics
#
# Filled after is weights computation:
#   is_weights      : list[torch.Tensor]   – per-token importance-sampling
#                                             correction weight, multiplied into
#                                             the per-token loss
#   loss_masks      : list[torch.Tensor]   – per-token loss mask, possibly
#                                             zeroed at OOB tokens/seqs by
#                                             ``is_correction.action="mask"``
#   raw_loss_masks  : list[torch.Tensor]   – pre-IS loss mask snapshot, used
#                                             by OPSM and compute_policy_loss
#                                             so they see the original batch
#                                             (same object as loss_masks when
#                                             ``action="clip"`` or IS disabled)
#   is_metrics      : dict[str, float]     – IS correction metrics
#
# Optional:
#   rollout_log_probs       : list[torch.Tensor] | None
#   multimodal_train_inputs : list[list[str] | None]
#                             – one entry per Segment row; the hashes (in pad order) of the images
#                               whose pad run lies in that Segment. None for rows without images.
#   image_table             : dict[str, dict[str, torch.Tensor]]
#                             – shard-level, NOT row-aligned: image hash -> {pixel_values,
#                               image_grid_thw}, one copy per distinct image. Both multimodal keys
#                               are absent for text-only shards.
RolloutBatch = dict[
    str, list[torch.Tensor] | list[int] | list[float] | list[str] | dict[str, float] | None
]

# Data returned by a teacher worker to a train worker.
# Each teacher worker ``ray.put``s one TeacherData per train_dp_rank.
#
# Fields:
#   teacher_log_probs      : list[torch.Tensor] | None
#   teacher_topk_logprobs  : list[torch.Tensor] | None
#   teacher_topk_indices   : list[torch.Tensor] | None
#   teacher_hidden_states  : list[torch.Tensor] | None
#   seq_index              : list[int]  – position of each seq within the original
#                                        rollout_data_ref[train_dp_rank].ref
TeacherData = dict[str, list[torch.Tensor] | list[int] | None]

def to_torch_dtype(v: torch.dtype | str) -> torch.dtype:
    """Convert string dtype like "torch.bfloat16" to actual torch.dtype"""
    if isinstance(v, str):
        dtype_name = v.split(".")[-1]
        if not hasattr(torch, dtype_name):
            raise ValueError(f"Unsupported dtype string: {v}")
        v = getattr(torch, dtype_name)
    return v


def _unwrap_optional(hint: Any) -> Any:
    """Unwrap ``Optional[T]`` / ``T | None`` to ``T`` when there is a single non-None type."""
    if get_origin(hint) in (Union, types.UnionType):
        non_none = [arg for arg in get_args(hint) if arg is not type(None)]
        if len(non_none) == 1:
            return non_none[0]
    return hint


def convert_overrides(overrides: dict[str, Any], hints: dict[str, Any]) -> dict[str, Any]:
    """Turn yaml strings into the dtypes / Enums the config fields declare."""
    converted = {}
    for k, v in overrides.items():
        hint = _unwrap_optional(hints.get(k))
        if hint is torch.dtype:
            v = to_torch_dtype(v)
        elif isinstance(hint, type) and issubclass(hint, Enum) and isinstance(v, str):
            # e.g. attention_backend: flash -> AttnBackend.flash. Megatron's enums
            # are plain Enum (no str mixin), so a raw string silently compares
            # unequal to every member instead of failing loudly.
            v = hint[v]
        converted[k] = v
    return converted
