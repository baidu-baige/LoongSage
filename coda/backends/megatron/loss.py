"""Loss computation for the CODA training pipeline.

Main components
---------------
* ``_aggregate_loss``  – aggregates packed per-token values (loss, entropy,
  etc.) into a scalar, either as a per-trajectory mean or a per-token sum.
* ``loss_function``    – framework-level loss wrapper consumed by the
  Megatron forward-backward scheduler.
* ``value_loss_function`` – the PPO critic's clipped value loss, with the same
  Megatron callback contract.
"""

from __future__ import annotations

import torch

from megatron.core import parallel_state as mpu
from omegaconf import DictConfig

from coda.algorithms.policy_loss import compute_policy_loss
from coda.algorithms.score_centering import score_centering_loss, score_centering_metrics
from coda.algorithms.kl_policy import compute_approx_kl
from coda.backends.megatron.kl_ctx import KLCtx
from coda.backends.megatron.logits_utils import compute_entropy, compute_log_probs
from coda.backends.megatron.vocab_parallel_score_centering import compute_vocab_parallel_centered_log_probs
from coda.algorithms.off_policy_seq_masking import compute_opsm_mask
from coda.utils.types import RolloutBatch
from coda.backends.megatron.cp_utils import (
    prepare_packed_targets,
    gather_and_slice_response,
)
from megatron.core.packed_seq_params import PackedSeqParams

# ════════════════════════════════════════════════════════════════════════
# Loss aggregation
# ════════════════════════════════════════════════════════════════════════

def _aggregate_loss(
    values: list[torch.Tensor],
    loss_masks: list[torch.Tensor],
    loss_agg_mode: str = "token-mean",
) -> torch.Tensor:
    """Aggregate per-trajectory loss tensors into a scalar.

    Each element of ``values`` is a 1-D per-token loss tensor for one trajectory;
    ``loss_masks`` are the corresponding token masks.

    * ``"seq-mean-token-mean"``: per-trajectory token mean, summed across trajectories.
    * ``"token-mean"``: sum of all masked tokens (Megatron divides by num_tokens externally).
    """
    if loss_agg_mode == "seq-mean-token-mean":
        return sum(
            (x_i * m).sum() / torch.clamp_min(m.sum(), 1)
            for x_i, m in zip(
                values, loss_masks, strict=False
            )
        )
    elif loss_agg_mode == "token-mean":
        loss_mask_tensor = torch.cat(loss_masks)
        values_tensor = torch.cat(values)
        return (loss_mask_tensor * values_tensor).sum()
    else:
        raise ValueError(f"Unknown loss_agg_mode: {loss_agg_mode!r}")


# ════════════════════════════════════════════════════════════════════════
# Framework loss function (Megatron callback)
# ════════════════════════════════════════════════════════════════════════


def loss_function(
    config: DictConfig,
    batch: RolloutBatch,
    packed_seq_params: PackedSeqParams,
    gkd_policy,
    output_tensor: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, list[str] | torch.Tensor]]:
    """Framework-level loss wrapper called inside the Megatron scheduler.

    Supports three modes based on OPD config:
    1. Pure GKD (gkd_ratio==1, pg_ratio==0): only KL loss, no RL.
    2. Mixed (0 < gkd_ratio < 1): weighted combination of RL + KL.
    3. Pure RL (gkd_ratio==0 or OPD disabled): standard policy gradient.

    Returns the Megatron-expected 3-tuple ``(loss, denominator, metrics_dict)``,
    where ``denominator`` is num_tokens (token-mean) or num_sequences (seq-mean).
    """
    cp_size = mpu.get_context_parallel_world_size()
    cp_partition_mode = config.megatron.model.cp_partition_mode
    loss_masks = batch["loss_masks"]
    loss_agg_mode = config.algorithm.loss_agg_mode

    num_tokens = torch.cat(loss_masks).sum().item()
    num_sequences = sum(1 for m in loss_masks if m.any())

    reported_metrics = {
        "num_tokens": num_tokens,
        "num_sequences": num_sequences,
    }

    collected = {}
    temperature = config.trainer.temperature

    # Always compute entropy: reported as a metric in every mode and reused as
    # the entropy-loss term when entropy_coef != 0.
    entropy_list = compute_entropy(
        batch["total_lengths"], batch["response_lengths"],
        output_tensor.clone(), temperature,
        cp_partition_mode=cp_partition_mode,
    )
    entropy_sum = (torch.cat(entropy_list) * torch.cat(loss_masks)).sum().item()
    reported_metrics["train/entropy"] = entropy_sum
    collected["entropy"] = entropy_list

    entropy_coef = config.algorithm.entropy_coef
    rl_loss = torch.tensor(0.0, device=output_tensor.device)
    gkd_loss = torch.tensor(0.0, device=output_tensor.device)

    gkd_ratio = config.opd.gkd_ratio if config.opd.enable else 0.0
    pure_gkd = gkd_ratio == 1.0
    if not pure_gkd:
        packed_targets = prepare_packed_targets(batch["tokens"], cp_partition_mode=cp_partition_mode)

        score_centering_enabled = config.algorithm.score_centering.enable
        log_probs_list = compute_log_probs(
            packed_targets,
            batch["total_lengths"],
            batch["response_lengths"],
            # compute_log_probs mutates logits in-place; clone only when the KL
            # path below (gkd_ratio > 0) or score centering still needs the
            # original output_tensor.
            output_tensor.clone() if gkd_ratio > 0 or score_centering_enabled else output_tensor,
            temperature=temperature,
            cp_partition_mode=cp_partition_mode,
        )
        collected["log_probs"] = log_probs_list
        old_log_probs = (
            batch.get("rollout_log_probs")
            if config.trainer.use_rollout_log_probs
            else batch.get("old_log_probs")
        )
        is_weights = batch.get("is_weights")

        # compute_policy_loss uses the IS/M2PO-modified loss_masks for per-token
        # loss computation, with raw_loss_masks available via kwargs for loss
        # functions that need the original mask (e.g. for metric normalization).
        # When IS correction is disabled or uses ``action="clip"``, and M2PO is
        # disabled, raw and current masks hold the same values so this is a no-op.
        raw_loss_masks = batch.get("raw_loss_masks") or loss_masks

        # OPSM: compute per-sample mask but leave ``loss_masks`` untouched so
        # ``compute_policy_loss`` and all downstream aggregation see the full
        # pre-OPSM batch. The mask is applied to the per-token policy loss
        # below.
        opsm_metrics: dict[str, float] = {}
        opsm_masks: list[torch.Tensor] | None = None
        if config.algorithm.opsm.enable:
            opsm_masks, opsm_metrics = compute_opsm_mask(
                config,
                log_probs=collected["log_probs"],
                old_log_probs=old_log_probs,
                advantages=batch.get("advantages"),
                loss_masks=raw_loss_masks,
            )

        per_token_loss, rl_metrics = compute_policy_loss(
            config=config.algorithm,
            old_log_prob=old_log_probs,
            log_prob=collected["log_probs"],
            advantages=batch.get("advantages"),
            loss_masks=loss_masks,
            raw_loss_masks=raw_loss_masks,
        )

        # Apply OPSM mask AFTER compute_policy_loss: zero the per-token loss for
        # filtered sequences while keeping the original ``loss_masks`` as the
        # aggregation denominator.
        if opsm_masks is not None:
            per_token_loss = [l * m for l, m in zip(per_token_loss, opsm_masks)]

        if is_weights is not None:
            per_token_loss = [l * w for l, w in zip(per_token_loss, is_weights)]

        # Score centering: -A * centered_log_probs, where centered_log_probs = sg[w_y] * log p_y - correction.
        # Its IS weights cover the sampled token, the head and the tail and come from the current logits,
        # so no precomputed is_weights reach this branch.
        if score_centering_enabled:
            centered_log_probs, centering_token_metrics = compute_vocab_parallel_centered_log_probs(
                config, batch, output_tensor, packed_targets
            )
            per_token_loss = score_centering_loss(batch["advantages"], centered_log_probs)
            reported_metrics.update(
                score_centering_metrics(
                    centering_token_metrics, loss_masks, config.algorithm.is_correction.enable
                )
            )

        pg_loss = _aggregate_loss(per_token_loss, loss_masks, loss_agg_mode)
        rl_loss = pg_loss
        if entropy_coef != 0.0:
            entropy_loss = _aggregate_loss(
                collected["entropy"], loss_masks, loss_agg_mode,
            )
            rl_loss = pg_loss - entropy_coef * entropy_loss

        # Reference-model KL penalty. Cat all three log-prob lists, one
        # compute_approx_kl call, aggregate via _aggregate_loss, then add to rl_loss.
        ref_kl = config.algorithm.ref_kl
        if ref_kl.enable:
            lp_cat = torch.cat(collected["log_probs"])
            old_cat = torch.cat(old_log_probs)
            ref_cat = torch.cat(batch["ref_log_probs"])
            imp = torch.exp(lp_cat - old_cat) if ref_kl.use_unbiased_kl else None
            kl_cat = compute_approx_kl(lp_cat, ref_cat, ref_kl.kl_type, imp)
            kl_list = list(kl_cat.split([t.size(0) for t in collected["log_probs"]]))
            kl_loss = _aggregate_loss(kl_list, loss_masks, loss_agg_mode)
            rl_loss = rl_loss + ref_kl.coef * kl_loss
            reported_metrics["train/ref_loss"] = kl_loss.item()

        reported_metrics.update(rl_metrics)
        reported_metrics.update(opsm_metrics)
        reported_metrics["train/pg_loss"] = pg_loss.item()

    if gkd_ratio > 0:
        ctx = KLCtx(
            batch,
            output_tensor,
            packed_seq_params,
            temperature=temperature,
            cp_partition_mode=cp_partition_mode,
        )

        # Compute KL — returns CP-local full-seq per_token_kl plus a dict of
        # extra per-token metrics in the SAME CP-local full-seq format.
        per_token_kl, kl_metrics = gkd_policy.compute_kl(config, ctx)

        # All policies return CP-local full-seq; gather + response-slice uniformly.
        per_token_kl = gather_and_slice_response(
            per_token_kl, batch["total_lengths"], batch["response_lengths"],
            cp_partition_mode=cp_partition_mode,
        )

        gkd_loss = _aggregate_loss(per_token_kl, loss_masks, loss_agg_mode)
        reported_metrics["train/opd_loss"] = gkd_loss.item()

        # Loss-mask-weighted sums; _collect_loss_metrics divides each by
        # num_tokens to yield the per-token mean.  "kl" is the mean per-token KL
        # (distinct from gkd_loss, which follows loss_agg_mode).  Each kl_metric
        # shares per_token_kl's CP-local full-seq shape, so it goes through the
        # same gather + response-slice + masked-sum pipeline.
        loss_mask_cat = torch.cat(loss_masks)
        reported_metrics["train/opd_kl"] = (torch.cat(per_token_kl) * loss_mask_cat).sum().item()
        for name, per_token_values in kl_metrics.items():
            sliced = gather_and_slice_response(
                per_token_values, batch["total_lengths"], batch["response_lengths"],
                cp_partition_mode=cp_partition_mode,
            )
            reported_metrics[f"train/opd_{name}"] = (torch.cat(sliced) * loss_mask_cat).sum().item()

        # Entropy gap: |Σ H(teacher) - Σ H(student)|
        teacher_entropy_list = batch["teacher_entropy"]
        teacher_entropy_sum = (torch.cat(teacher_entropy_list) * torch.cat(loss_masks)).sum().item()
        reported_metrics["train/opd_teacher_entropy"] = teacher_entropy_sum
        reported_metrics["train/opd_entropy_gap"] = abs(teacher_entropy_sum - reported_metrics["train/entropy"])

    loss = (1 - gkd_ratio) * rl_loss + gkd_ratio * gkd_loss
    reported_metrics["train/loss"] = loss.item()

    # Megatron averages the loss over CP ranks; pre-multiply so the summed
    # per-token loss is preserved after that division.
    loss = loss * cp_size

    return (
        loss,
        torch.tensor(
            num_tokens if loss_agg_mode == "token-mean" else num_sequences,
            dtype=torch.int,
            device=output_tensor.device,
        ),
        reported_metrics,
    )

# ════════════════════════════════════════════════════════════════════════
# PPO critic: value predictions and value loss
# ════════════════════════════════════════════════════════════════════════

def response_values(
    config: DictConfig,
    batch: RolloutBatch,
    output_tensor: torch.Tensor,
) -> list[torch.Tensor]:
    """Value-head output ``[1, T_local, 1]`` -> per-row response values.

    Sliced exactly like the log-probs (the value at position ``t-1`` belongs to
    response token ``t``) and CP all-gathered, so every CP rank holds full rows
    while gradients only flow through its own chunk.
    """
    values = output_tensor.squeeze(0).squeeze(-1).float()
    return gather_and_slice_response(
        [values], batch["total_lengths"], batch["response_lengths"],
        cp_partition_mode=config.megatron.model.cp_partition_mode,
    )


def value_loss_function(
    config: DictConfig,
    batch: RolloutBatch,
    packed_seq_params: PackedSeqParams,
    gkd_policy,
    output_tensor: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Clipped PPO value loss.

    Per token ``0.5 * max((v - R)^2, (clip(v, v_old ± value_clip) - R)^2)``,
    aggregated with ``algorithm.loss_agg_mode``. Same ``(loss, denominator,
    metrics)`` contract as :func:`loss_function`; the extra metrics are
    masked token sums, normalized by ``_collect_loss_metrics``.
    """
    cp_size = mpu.get_context_parallel_world_size()
    loss_masks = batch["loss_masks"]
    loss_agg_mode = config.algorithm.loss_agg_mode
    value_clip = config.algorithm.ppo.value_clip

    # Whole micro-batch at once on the concatenated response tokens.
    values = torch.cat(response_values(config, batch, output_tensor))
    old_values = torch.cat(batch["old_values"])
    returns = torch.cat(batch["returns"])
    mask = torch.cat(loss_masks)

    values_clipped = old_values + (values - old_values).clamp(-value_clip, value_clip)
    unclipped_losses = (values - returns) ** 2
    clipped_losses = (values_clipped - returns) ** 2
    per_token_losses = 0.5 * torch.max(unclipped_losses, clipped_losses)

    # Split back per row only for the (possibly per-sequence) aggregation.
    loss = _aggregate_loss(
        list(per_token_losses.split(batch["response_lengths"])), loss_masks, loss_agg_mode
    )

    num_tokens = mask.sum().item()
    num_sequences = sum(1 for m in loss_masks if m.any())
    with torch.no_grad():
        reported_metrics = {
            "num_tokens": num_tokens,
            "num_sequences": num_sequences,
            "train/value_loss": loss.item(),
            "train/value_clipfrac": ((clipped_losses > unclipped_losses).float() * mask).sum().item(),
        }

    # Megatron averages the loss over CP ranks; pre-multiply so the summed
    # per-token loss is preserved after that division.
    loss = loss * cp_size

    return (
        loss,
        torch.tensor(
            num_tokens if loss_agg_mode == "token-mean" else num_sequences,
            dtype=torch.int,
            device=output_tensor.device,
        ),
        reported_metrics,
    )
