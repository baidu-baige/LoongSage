"""Vocab-parallel score centering (arXiv:2609.20807) for the Megatron backend.

Holds the TP/CP plumbing of the centering term whose math lives in
:mod:`coda.algorithms.score_centering`:

* :class:`_VocabParallelGatherLogp` — differentiable full-softmax trainer
  log-probs at given token ids over the TP-sharded vocabulary.
* :func:`compute_vocab_parallel_centered_log_probs` — the training entry point, which aligns the
  response-space rollout sequences with the CP-local logits.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.distributed as dist
from megatron.core import parallel_state as mpu
from omegaconf import DictConfig

from coda.algorithms.score_centering import (
    _IS_ONLY_METRICS,
    compute_centered_log_probs,
    is_weight_fn,
)
from coda.backends.megatron.cp_utils import (
    gather_and_slice_response,
    pack_response_to_cp,
)
from coda.backends.megatron.logits_utils import (
    map_global_vocab_ids_to_local,
    prepare_packed_logits,
    vocab_parallel_logsumexp,
)
from coda.utils.types import RolloutBatch

# Rows per fp32 softmax chunk, bounding the transient to _ROW_CHUNK * local_vocab * 4 bytes.
_ROW_CHUNK = 4096


class _VocabParallelGatherLogp(torch.autograd.Function):
    """Differentiable full-softmax log-probs [n, m] at global ``token_ids`` [n, m] (0 where id < 0).

    Output is identical on every TP rank; backward runs on the local vocab shard with no TP
    reduction (downstream ops produce identical ``grad_log_probs`` across TP ranks). Does not modify
    ``logits``.
    """

    @staticmethod
    def forward(ctx, logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        """Compute full-vocab ``log_probs`` [n, m] at global ``token_ids`` from TP-sharded ``logits`` [n, V / tp]."""
        tp_group = mpu.get_tensor_model_parallel_group()

        # 1. Global log-partition function log_z = log(sum_v exp(logits[v])) across all TP shards.
        log_z = vocab_parallel_logsumexp(
            logits,
            tp_group,
            row_chunk=_ROW_CHUNK,
            fp32=True,
        )

        # 2. Gather target logits owned by this TP shard (0 elsewhere), then sum across TP so
        #    every rank holds the complete [n, m] token_logits.
        local_ids, in_shard = map_global_vocab_ids_to_local(token_ids, logits.size(-1))
        token_logits = logits.gather(-1, local_ids).float().masked_fill_(~in_shard, 0.0)
        dist.all_reduce(token_logits, op=dist.ReduceOp.SUM, group=tp_group)

        # 3. Subtract global log_z and zero out invalid (< 0) slots, which would otherwise hold -log_z.
        #    Save logits + log_z instead of full probs to avoid materializing an [n, V / tp] fp32 buffer.
        valid = token_ids >= 0
        log_probs = token_logits.sub_(log_z.unsqueeze(-1)).masked_fill_(~valid, 0.0)
        ctx.save_for_backward(logits, log_z, local_ids, valid, in_shard)
        return log_probs

    @staticmethod
    def backward(ctx, grad_log_probs: torch.Tensor):
        """Compute gradients for the local TP shard ``logits`` [n, V / tp] from ``grad_log_probs`` [n, m].

        Forward computed ``log_probs[k] = logits[id_k] - log_z`` for each valid token ``id_k``.
        Its gradient on each vocab token ``j`` has two parts:
          1. All tokens: ``-probs[j] * sum(valid grad_log_probs)`` (from ``-log_z``).
          2. Queried tokens in this shard: ``+grad_log_probs[k]`` added to ``id_k`` (from ``logits[id_k]``).

        No TP communication is needed because ``grad_log_probs`` and ``log_z`` are identical across ranks.
        """
        logits, log_z, local_ids, valid, in_shard = ctx.saved_tensors

        # Mask out padding (< 0) globally for grad_sum, then narrow to this TP shard for scatter_add_.
        grad_valid = grad_log_probs.float().masked_fill(~valid, 0.0)
        grad_sum = grad_valid.sum(dim=-1)
        grad_in_shard = grad_valid.masked_fill(~in_shard, 0.0)

        # Recompute probs and accumulate gradients in row chunks to bound peak fp32 memory.
        grad_logits = torch.empty_like(logits)
        for start in range(0, logits.size(0), _ROW_CHUNK):
            rows = slice(start, start + _ROW_CHUNK)
            probs = (logits[rows].float() - log_z[rows].unsqueeze(-1)).exp_()
            chunk_grad = probs.mul_(-grad_sum[rows].unsqueeze(-1))
            # scatter_add_ accumulates duplicate token IDs on the same row; out-of-shard slots have
            # local_ids=0 and grad_in_shard=0, so they are safe no-ops.
            chunk_grad.scatter_add_(-1, local_ids[rows], grad_in_shard[rows])
            grad_logits[rows] = chunk_grad
        return grad_logits, None


def _concat_rollout_head(batch: RolloutBatch, key: str, topk: int, device: torch.device) -> torch.Tensor:
    """Concatenate the leading ``topk`` columns of per-sequence rollout arrays (numpy on CPU) onto ``device``."""
    return torch.from_numpy(np.concatenate([np.asarray(seq)[:, :topk] for seq in batch[key]])).to(device)


def compute_vocab_parallel_centered_log_probs(
    config: DictConfig,
    batch: RolloutBatch,
    output_tensor: torch.Tensor,
    packed_targets: torch.Tensor,
) -> tuple[list[torch.Tensor], dict[str, list[torch.Tensor]]]:
    """Centered per-token scores ``sg[w_y] * log p_y - correction`` of a micro-batch.

    Returns one response-space tensor per sequence; the policy loss is ``-A * centered_log_probs``.
    Also returns the detached token metrics of :func:`compute_centered_log_probs` (omitting IS-only
    metrics when ``is_correction`` is disabled), each a list of response-space tensors keyed by name.
    IS weights and tail scaling are computed from ``output_tensor``, the current trainer logits.
    Does not modify ``output_tensor``.
    """
    algo = config.algorithm
    cp_partition_mode = config.megatron.model.cp_partition_mode
    total_lengths, response_lengths = batch["total_lengths"], batch["response_lengths"]
    logits = prepare_packed_logits(output_tensor, config.trainer.temperature)
    packed_len = logits.size(0)
    device = logits.device
    topk = int(algo.score_centering.topk)

    # 1. Rollout side: pack response-space top-k head and sampled-token log-probs to CP-local rows.
    packed_rollout_head_ids = pack_response_to_cp(
        _concat_rollout_head(batch, "rollout_topk_ids", topk, device).long(),
        total_lengths, response_lengths, -1, packed_len, cp_partition_mode,
    )
    packed_rollout_head_log_probs = pack_response_to_cp(
        _concat_rollout_head(batch, "rollout_topk_log_probs", topk, device),
        total_lengths, response_lengths, 0, packed_len, cp_partition_mode,
    )
    packed_rollout_log_probs = pack_response_to_cp(
        torch.cat(batch["rollout_log_probs"]),
        total_lengths, response_lengths, 0, packed_len, cp_partition_mode,
    )

    # 2. Trainer side: differentiable full-softmax log-probs at [packed_targets, packed_head_ids].
    packed_target_and_head_ids = torch.cat([packed_targets.unsqueeze(-1), packed_rollout_head_ids], dim=-1)
    packed_train_all_log_probs = _VocabParallelGatherLogp.apply(logits, packed_target_and_head_ids)
    packed_train_log_probs = packed_train_all_log_probs[:, 0]
    packed_train_head_log_probs = packed_train_all_log_probs[:, 1:]

    # 3. IS weights and centered score on CP-local rows, then gather and slice back to response space.
    packed_centered_log_probs, packed_token_metrics = compute_centered_log_probs(
        is_weight_fn(algo.is_correction),
        train_head_log_probs=packed_train_head_log_probs,
        rollout_head_log_probs=packed_rollout_head_log_probs,
        train_log_probs=packed_train_log_probs,
        rollout_log_probs=packed_rollout_log_probs,
        head_mask=packed_rollout_head_ids >= 0,
    )
    metric_names = [
        name for name in packed_token_metrics
        if algo.is_correction.enable or name not in _IS_ONLY_METRICS
    ]
    # One CP gather for the centered score (column 0, carrying autograd on this CP rank)
    # and all reported token metrics (remaining columns, detached).
    stacked = torch.stack(
        [packed_centered_log_probs, *(packed_token_metrics[name] for name in metric_names)],
        dim=-1,
    )
    per_seq = gather_and_slice_response([stacked], total_lengths, response_lengths, cp_partition_mode)
    centered_log_probs = [seq[:, 0] for seq in per_seq]
    token_metrics = {
        name: [seq[:, i].detach() for seq in per_seq]
        for i, name in enumerate(metric_names, start=1)
    }
    return centered_log_probs, token_metrics
