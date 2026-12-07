"""Score centering for train-inference mismatch (arXiv:2609.20807).

Under a mismatched sampler q, the REINFORCE update at a prefix carries a drift
term ``E_q[R] * E_q[∇log p]`` that pulls the trainer toward the sampler and
compounds across weight syncs. Score centering subtracts the expected score
under q from the sampled token's score, which cancels the drift exactly.

The sampler's top-k head is recorded per response token at rollout time; the
tail beyond it is modelled with the trainer's distribution rescaled to the
sampler's tail mass, so the centering term only touches the k head tokens.
That tail model assumes q is the full softmax; truncating or logit-editing
sampling parameters are rejected.

This module holds the config checks shared by the trainer and the rollout
engine, and the backend-independent math of the centering term: the stop-gradient
coefficients of the sampled token and head (:func:`compute_centering_coeffs`),
the centered score and its per-token metrics (:func:`compute_centered_log_probs`),
the loss (:func:`score_centering_loss`) and the reported metrics
(:func:`score_centering_metrics`).

Per response token with sampled token y, advantage A, the trainer's current
distribution p, sampler distribution q and recorded head H, the loss is::

    -A * (sg[w_y] * log p_y - sum_{v in H} sg[q_v * w_v - scale * p_v] * log p_v)

    scale = rho * f(1 / rho), rho = (1 - q(H)) / (1 - p(H))

``w = f(p / q)`` are the IS weights (all 1 without is_correction), taken from
the current distribution under stop-gradient.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Mapping
from functools import reduce

import torch
from omegaconf import DictConfig

from coda.algorithms.is_correction import LOG_RATIO_BOUND

logger = logging.getLogger(__name__)

# Floor on head and tail probability masses to keep divisions well-conditioned.
MASS_FLOOR = 1e-6

# Per-token metrics reported only when algorithm.is_correction.enable is True.
_IS_ONLY_METRICS = ("is_weight", "is_clip_ratio")

# Sampling parameters that make the sampled distribution differ from softmax(logits / T).
# Each entry maps a parameter to the predicate that flags a non-default value.
_UNSUPPORTED_SAMPLING_PARAMS = {
    # Truncation: SGLang returns log-probs of the full softmax, then samples from a renormalized subset,
    # so the recorded q is not the distribution the token was drawn from.
    "top_k": lambda v: int(v) != -1,  # keeps only the top_k highest-logit tokens
    "top_p": lambda v: float(v) < 1.0,  # keeps the smallest head whose cumulative prob reaches top_p
    "min_p": lambda v: float(v) > 0.0,  # drops tokens below min_p * max prob
    # Logit edits: applied before the log-probs are taken, so q is what was sampled, but the trainer's p
    # does not see them. q - p becomes a state-dependent gap rather than numeric error, and masking gives
    # tokens q = 0 that the tail model q ≈ rho * p still assigns mass to.
    "repetition_penalty": lambda v: float(v) != 1.0,  # rescales logits of tokens already in prompt or output
    "frequency_penalty": lambda v: float(v) != 0.0,  # subtracts penalty * occurrence count of each output token
    "presence_penalty": lambda v: float(v) != 0.0,  # subtracts penalty from every token already in the output
    "min_new_tokens": lambda v: int(v) > 0,  # masks EOS and stop tokens until the minimum length
    "logit_bias": lambda v: bool(v),  # adds a fixed bias to the listed token ids
    "json_schema": lambda v: bool(v),  # grammar mask: output must match the JSON schema
    "regex": lambda v: bool(v),  # grammar mask: output must match the regex
    "ebnf": lambda v: bool(v),  # grammar mask: output must match the EBNF grammar
    "structural_tag": lambda v: bool(v),  # grammar mask: tagged spans (e.g. tool-call args) must match a schema
}

# Training-side features that select or drop tokens by the sampled outcome,
# which breaks the expectation the centering term is built on.
_INCOMPATIBLE_FEATURES = {
    "algorithm.m2po.enable": "M2PO masks tokens by their sampled IS ratio",
    "algorithm.opsm.enable": "OPSM drops sequences by their sampled KL and advantage sign",
    "opd.enable": "on-policy distillation is not supported with score centering yet",
}


def validate_train_config(config: DictConfig) -> None:
    """Reject training configs that score centering cannot run with. Call only when it is enabled."""
    algo = config.algorithm
    if algo.policy_loss != "reinforce":
        raise ValueError(f"score centering requires policy_loss=reinforce, got {algo.policy_loss!r}.")
    if int(algo.score_centering.topk) <= 0:
        raise ValueError(f"score_centering.topk must be positive, got {algo.score_centering.topk}.")
    if algo.is_correction.enable and algo.is_correction.level != "token":
        raise ValueError(
            f"score centering requires is_correction.level=token, got {algo.is_correction.level!r}."
        )
    for key, reason in _INCOMPATIBLE_FEATURES.items():
        if reduce(getattr, key.split("."), config):
            raise ValueError(f"score centering is incompatible with {key}: {reason}.")

    if (config.rollout.partial or config.fully_async.enable) and not algo.is_correction.enable:
        logger.warning(
            "score centering without is_correction on stale rollouts is unstable in the paper; "
            "consider is_correction with level=token."
        )


def validate_sampling_params(params: Mapping, where: str) -> None:
    """Reject SGLang sampling params that deviate from untruncated softmax(logits / T)."""
    unsupported = [
        f"{name}={params[name]!r}"
        for name, predicate in _UNSUPPORTED_SAMPLING_PARAMS.items()
        if params.get(name) is not None and predicate(params[name])
    ]
    if unsupported:
        raise ValueError(
            f"{where}: score centering needs untruncated sampling from softmax(logits / T), "
            f"but got {', '.join(unsupported)}. Remove them or disable algorithm.score_centering."
        )


def validate_rollout_config(config: DictConfig) -> None:
    """Reject rollout configs whose recorded log-probs would not be the sampled q.

    Call only when score centering is enabled, after the per-replica
    ``sglang_args`` are merged.
    """
    # SGLang returns pre-temperature log-probs when this is set, while the
    # sampler and the trainer both divide by T.
    temperature = float(config.trainer.temperature)
    env_key = "SGLANG_RETURN_ORIGINAL_LOGPROB"
    env_value = config.rollout.env_vars.get(env_key, os.environ.get(env_key))
    # Same parsing as sglang.srt.utils.get_bool_env_var.
    if temperature != 1.0 and str(env_value).lower() in ("true", "1"):
        raise ValueError(
            f"score centering with trainer.temperature={temperature} requires {env_key} unset: "
            "SGLang would return log-probs before temperature scaling."
        )

    for name, replica_cfg in config.rollout.sglang_replicas.items():
        if replica_cfg.num_nodes <= 0:
            continue
        # sglang_args is a ServerArgs passthrough; speculative_algorithm is absent unless set.
        algorithm = replica_cfg.sglang_args.get("speculative_algorithm")
        if algorithm:
            raise ValueError(
                f"rollout.sglang_replicas.{name}: score centering does not support speculative "
                f"decoding (speculative_algorithm={algorithm!r}) yet: the top-k log-probs of "
                "verified tokens are not checked against non-speculative decoding."
            )

    for idx, ds in enumerate(config.data_sources):
        validate_sampling_params(ds.completion_params or {}, f"data_sources[{idx}].completion_params")


def is_weight_fn(is_correction: DictConfig) -> Callable[[torch.Tensor], torch.Tensor]:
    """IS weight rule ``f`` of ``algorithm.is_correction``, as a function of the ratio ``r = p / q``.

    Constant 1 when IS correction is off, ``clamp(r, lower, upper)`` for action=clip and
    ``r * 1[lower <= r <= upper]`` for action=mask. action=mask zeroes the weight instead of
    dropping the token from the loss mask: selecting tokens by their sampled ratio would break
    the expectation centering relies on.
    """
    if not is_correction.enable:
        return torch.ones_like
    lower, upper = float(is_correction.lower_bound), float(is_correction.upper_bound)
    if is_correction.action == "clip":
        return lambda ratio: ratio.clamp(lower, upper)
    return lambda ratio: torch.where((ratio >= lower) & (ratio <= upper), ratio, torch.zeros_like(ratio))


def _ratio(log_ratio: torch.Tensor) -> torch.Tensor:
    """``exp`` of a log-ratio bounded like the ones of is_correction, keeping the ratio finite."""
    return log_ratio.clamp(-LOG_RATIO_BOUND, LOG_RATIO_BOUND).exp()


@torch.no_grad()
def compute_centering_coeffs(
    weight_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    train_head_log_probs: torch.Tensor,
    rollout_head_log_probs: torch.Tensor,
    train_log_probs: torch.Tensor,
    rollout_log_probs: torch.Tensor,
    head_mask: torch.Tensor,
    eps: float = MASS_FLOOR,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """IS weight of the sampled token and the residual that multiplies ``log p`` on the head.

    Both use the trainer's current distribution and carry no gradient. The centering term is
    ``sum_v head_prob_residual_v * log p_v``.

    Args:
        weight_fn: IS weight rule ``f`` on a ratio, see :func:`is_weight_fn`.
        train_head_log_probs: [n, k] trainer full-vocab log-probs of the head tokens.
        rollout_head_log_probs: [n, k] rollout full-vocab log-probs of the head tokens.
        train_log_probs: [n] trainer full-vocab log-prob of the sampled token.
        rollout_log_probs: [n] rollout full-vocab log-prob of the sampled token.
        head_mask: [n, k] head entries that take part; the rest get residual 0.
        eps: floor on tail probability masses.

    Returns:
        ``sampled_is_weights`` [n], ``f(p_y / q_y)``; ``head_prob_residual`` [n, k],
        ``q_v * f(p_v / q_v) - scale * p_v``; and, for monitoring, [n] tensors keyed
        ``rollout_head_mass`` ``q(H)``, ``train_head_mass`` ``p(H)``, ``kl`` (generalized
        ``KL(q_hat || p)`` with ``q_hat`` the head of q plus the modelled tail ``rho * p``),
        ``is_weight`` ``f(p_y / q_y)``, and ``is_clip_ratio`` (``1`` when ``f(p_y / q_y) != p_y / q_y``,
        ``0`` without IS correction).
    """
    train_head_probs = torch.where(head_mask, train_head_log_probs.exp(), 0.0)
    rollout_head_probs = torch.where(head_mask, rollout_head_log_probs.exp(), 0.0)

    head_is_ratios = _ratio(torch.where(head_mask, train_head_log_probs - rollout_head_log_probs, 0.0))
    sampled_is_ratios = _ratio(train_log_probs - rollout_log_probs)
    head_is_weights, sampled_is_weights = weight_fn(head_is_ratios), weight_fn(sampled_is_ratios)

    # Model the sampler tail as the trainer tail rescaled to the sampler's tail mass.
    train_head_mass, rollout_head_mass = train_head_probs.sum(dim=-1), rollout_head_probs.sum(dim=-1)
    train_tail_mass = (1.0 - train_head_mass).clamp_min(eps)
    rollout_tail_mass = (1.0 - rollout_head_mass).clamp_min(eps)
    tail_mass_ratio = rollout_tail_mass / train_tail_mass
    tail_scale = tail_mass_ratio * weight_fn(1.0 / tail_mass_ratio)

    head_prob_residual = rollout_head_probs * head_is_weights - tail_scale.unsqueeze(-1) * train_head_probs
    # Generalized KL(q_hat || p) = sum_i (q_i * log(q_i / p_i) - q_i + p_i) over the head and the
    # floored tail: equals ordinary KL(q_hat || p) when neither tail hits eps, and stays >= 0
    # (and 0 iff q_hat = p) even when a tail is floored at eps or fp32 sums drift slightly above 1.
    valid_kl = head_mask & (rollout_head_probs != 0)
    head_kl = (
        torch.where(valid_kl, rollout_head_probs * (rollout_head_log_probs - train_head_log_probs), 0.0)
        - rollout_head_probs
        + train_head_probs
    ).sum(dim=-1)
    tail_kl = rollout_tail_mass * tail_mass_ratio.log() - rollout_tail_mass + train_tail_mass
    is_clipped = (
        torch.zeros_like(sampled_is_ratios)
        if weight_fn is torch.ones_like
        else (sampled_is_weights != sampled_is_ratios).to(sampled_is_ratios.dtype)
    )
    distribution_metrics = {
        "rollout_head_mass": rollout_head_mass,
        "train_head_mass": train_head_mass,
        "kl": (head_kl + tail_kl).clamp_min(0.0),
        "is_weight": sampled_is_weights,
        "is_clip_ratio": is_clipped,
    }
    return sampled_is_weights, head_prob_residual, distribution_metrics


def compute_centered_log_probs(
    weight_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    train_head_log_probs: torch.Tensor,
    rollout_head_log_probs: torch.Tensor,
    train_log_probs: torch.Tensor,
    rollout_log_probs: torch.Tensor,
    head_mask: torch.Tensor,
    eps: float = MASS_FLOOR,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Per-token centered score ``sg[w_y] * log p_y - sum_v sg[c_v] * log p_v`` and its token metrics.

    The score is differentiable with respect to ``train_log_probs`` and ``train_head_log_probs``
    (full-softmax normalized on input). The token metrics are detached [n] tensors: ``correction``,
    the centering term ``sum_v c_v * log p_v``; ``rollout_head_mass`` ``q(H)``; ``train_head_mass``
    ``p(H)``; ``kl``, generalized ``KL(q_hat || p)``; ``is_weight``, the sampled IS weight ``w_y``;
    and ``is_clip_ratio``, ``1`` when ``w_y != p_y / q_y`` (``0`` without IS correction).
    """
    sampled_is_weights, head_prob_residual, distribution_metrics = compute_centering_coeffs(
        weight_fn,
        train_head_log_probs=train_head_log_probs,
        rollout_head_log_probs=rollout_head_log_probs,
        train_log_probs=train_log_probs,
        rollout_log_probs=rollout_log_probs,
        head_mask=head_mask,
        eps=eps,
    )
    safe_head_log_probs = train_head_log_probs.masked_fill(~head_mask, 0.0)
    correction = (head_prob_residual * safe_head_log_probs).sum(dim=-1)
    token_metrics = {"correction": correction.detach(), **distribution_metrics}
    return sampled_is_weights * train_log_probs - correction, token_metrics


def score_centering_loss(
    advantages: list[torch.Tensor],
    centered_log_probs: list[torch.Tensor],
) -> list[torch.Tensor]:
    """Per-token ``-A * centered_log_probs``, one tensor per sequence."""
    return [-adv * clp for adv, clp in zip(advantages, centered_log_probs, strict=True)]


def score_centering_metrics(
    token_metrics: dict[str, list[torch.Tensor]],
    loss_masks: list[torch.Tensor],
    is_correction_enabled: bool,
) -> dict[str, float]:
    """Loss-mask-weighted sums of the per-token metrics, as ``train/sc_*`` metrics.

    The caller's metric collector divides each sum by ``num_tokens``. ``sc_is_weight`` and
    ``sc_is_clip_ratio`` are reported only with is_correction, since the weights are all 1 and
    never clipped otherwise.
    """
    names = [
        name for name in token_metrics
        if is_correction_enabled or name not in _IS_ONLY_METRICS
    ]
    if not names:
        return {}
    mask = torch.cat(loss_masks).float()
    stacked = torch.stack([torch.cat(token_metrics[name]).float() for name in names], dim=0)
    sums = torch.where(mask != 0, stacked * mask, 0.0).sum(dim=-1).tolist()
    return {f"train/sc_{name}": total for name, total in zip(names, sums, strict=True)}
