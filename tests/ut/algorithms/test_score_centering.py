"""Unit tests for score centering: the config checks and the centering math against dense oracles."""

import logging

import pytest
import torch
from omegaconf import OmegaConf

from coda.algorithms.score_centering import (
    compute_centered_log_probs,
    compute_centering_coeffs,
    is_weight_fn,
    score_centering_loss,
    validate_rollout_config,
    validate_sampling_params,
    validate_train_config,
)


def make_config(**overrides):
    """Every key the score-centering checks read, with score centering on and nothing else."""
    base = {
        "fully_async": {"enable": False},
        "opd": {"enable": False},
        "trainer": {"temperature": 1.0},
        "rollout": {
            "partial": False,
            "env_vars": {},
            "sglang_replicas": {
                "regular": {"num_nodes": 1, "sglang_args": {}},
                "prefill": {"num_nodes": 0, "sglang_args": {}},
                "decode": {"num_nodes": 0, "sglang_args": {}},
            },
        },
        "data_sources": [{"completion_params": {}}],
        "algorithm": {
            "policy_loss": "reinforce",
            "score_centering": {"enable": True, "topk": 128},
            "is_correction": {"enable": False, "level": "token"},
            "m2po": {"enable": False},
            "opsm": {"enable": False},
        },
    }
    cfg = OmegaConf.create(base)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.create(overrides))
    return cfg


# ---------------------------------------------------------------------------
# validate_train_config
# ---------------------------------------------------------------------------

def test_train_config_accepts_reinforce():
    validate_train_config(make_config())


def test_train_config_accepts_token_level_is_correction():
    validate_train_config(make_config(algorithm={"is_correction": {"enable": True, "level": "token"}}))


@pytest.mark.parametrize("policy_loss", ["grpo", "ppo", "gspo"])
def test_train_config_rejects_clipped_policy_loss(policy_loss):
    with pytest.raises(ValueError, match="policy_loss=reinforce"):
        validate_train_config(make_config(algorithm={"policy_loss": policy_loss}))


@pytest.mark.parametrize("topk", [0, -1])
def test_train_config_rejects_non_positive_topk(topk):
    with pytest.raises(ValueError, match="topk must be positive"):
        validate_train_config(make_config(algorithm={"score_centering": {"topk": topk}}))


@pytest.mark.parametrize("level", ["sequence", "geometric"])
def test_train_config_rejects_sequence_level_is_correction(level):
    cfg = make_config(algorithm={"is_correction": {"enable": True, "level": level}})
    with pytest.raises(ValueError, match="is_correction.level=token"):
        validate_train_config(cfg)


def test_train_config_ignores_level_when_is_correction_disabled():
    validate_train_config(make_config(algorithm={"is_correction": {"enable": False, "level": "sequence"}}))


@pytest.mark.parametrize(
    "overrides, key",
    [
        ({"algorithm": {"m2po": {"enable": True}}}, "algorithm.m2po.enable"),
        ({"algorithm": {"opsm": {"enable": True}}}, "algorithm.opsm.enable"),
        ({"opd": {"enable": True}}, "opd.enable"),
    ],
)
def test_train_config_rejects_incompatible_features(overrides, key):
    with pytest.raises(ValueError, match=key.replace(".", r"\.")):
        validate_train_config(make_config(**overrides))


@pytest.mark.parametrize(
    "overrides",
    [{"rollout": {"partial": True}}, {"fully_async": {"enable": True}}],
)
def test_train_config_warns_on_stale_rollouts_without_is(overrides, caplog):
    with caplog.at_level(logging.WARNING, logger="coda.algorithms.score_centering"):
        validate_train_config(make_config(**overrides))
    assert "without is_correction on stale rollouts" in caplog.text


def test_train_config_does_not_warn_on_stale_rollouts_with_is(caplog):
    cfg = make_config(rollout={"partial": True}, algorithm={"is_correction": {"enable": True}})
    with caplog.at_level(logging.WARNING, logger="coda.algorithms.score_centering"):
        validate_train_config(cfg)
    assert caplog.text == ""


# ---------------------------------------------------------------------------
# validate_sampling_params / validate_rollout_config
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "params",
    [
        {},
        {"top_p": 1.0, "top_k": -1, "min_p": 0.0},
        {"repetition_penalty": 1.0, "frequency_penalty": 0.0, "presence_penalty": 0.0},
        {"stop": ["</think>"], "skip_special_tokens": True, "sampling_seed": 7},
    ],
)
def test_sampling_params_accepts_untruncated(params):
    validate_sampling_params(params, "here")


@pytest.mark.parametrize(
    "params, name",
    [
        ({"top_k": 20}, "top_k"),
        ({"top_k": 1}, "top_k"),
        ({"top_k": 0}, "top_k"),
        ({"top_p": 0.95}, "top_p"),
        ({"min_p": 0.05}, "min_p"),
        ({"repetition_penalty": 1.05}, "repetition_penalty"),
        ({"frequency_penalty": 0.1}, "frequency_penalty"),
        ({"presence_penalty": 0.1}, "presence_penalty"),
        ({"min_new_tokens": 8}, "min_new_tokens"),
        ({"logit_bias": {"42": -100.0}}, "logit_bias"),
        ({"json_schema": "{}"}, "json_schema"),
        ({"regex": "[0-9]+"}, "regex"),
        ({"ebnf": "root ::= \"a\""}, "ebnf"),
    ],
)
def test_sampling_params_rejects_truncation_and_logit_edits(params, name):
    with pytest.raises(ValueError, match=f"here: .*{name}="):
        validate_sampling_params(params, "here")


def test_sampling_params_reports_multiple_unsupported_params():
    with pytest.raises(ValueError, match=r"top_k=20.*top_p=0\.9"):
        validate_sampling_params({"top_k": 20, "top_p": 0.9}, "here")


def test_rollout_config_accepts_defaults():
    validate_rollout_config(make_config())


def test_rollout_config_rejects_truncated_data_source():
    cfg = make_config(data_sources=[{"completion_params": {}}, {"completion_params": {"top_p": 0.95, "top_k": 20}}])
    with pytest.raises(ValueError, match=r"data_sources\[1\]\.completion_params: .*top_k=20.*top_p=0\.95"):
        validate_rollout_config(cfg)


def test_rollout_config_accepts_null_completion_params():
    validate_rollout_config(make_config(data_sources=[{"completion_params": None}]))


@pytest.mark.parametrize("value", ["1", "true", "True"])
def test_rollout_config_rejects_original_logprob_with_temperature(value):
    cfg = make_config(trainer={"temperature": 0.7}, rollout={"env_vars": {"SGLANG_RETURN_ORIGINAL_LOGPROB": value}})
    with pytest.raises(ValueError, match="SGLANG_RETURN_ORIGINAL_LOGPROB"):
        validate_rollout_config(cfg)


def test_rollout_config_reads_original_logprob_from_process_env(monkeypatch):
    monkeypatch.setenv("SGLANG_RETURN_ORIGINAL_LOGPROB", "1")
    with pytest.raises(ValueError, match="SGLANG_RETURN_ORIGINAL_LOGPROB"):
        validate_rollout_config(make_config(trainer={"temperature": 0.7}))


def test_rollout_config_rollout_env_overrides_process_env(monkeypatch):
    monkeypatch.setenv("SGLANG_RETURN_ORIGINAL_LOGPROB", "1")
    cfg = make_config(trainer={"temperature": 0.7}, rollout={"env_vars": {"SGLANG_RETURN_ORIGINAL_LOGPROB": "0"}})
    validate_rollout_config(cfg)


def test_rollout_config_allows_original_logprob_at_unit_temperature():
    # Pre- and post-temperature log-probs coincide at T = 1.
    cfg = make_config(rollout={"env_vars": {"SGLANG_RETURN_ORIGINAL_LOGPROB": "1"}})
    validate_rollout_config(cfg)


def test_rollout_config_rejects_speculative_decoding():
    cfg = make_config(rollout={"sglang_replicas": {"regular": {"sglang_args": {"speculative_algorithm": "EAGLE"}}}})
    with pytest.raises(ValueError, match=r"sglang_replicas\.regular: .*speculative"):
        validate_rollout_config(cfg)


def test_rollout_config_skips_unused_replica_groups():
    # prefill has no nodes, so its sglang_args never launch an engine.
    cfg = make_config(rollout={"sglang_replicas": {"prefill": {"sglang_args": {"speculative_algorithm": "EAGLE"}}}})
    validate_rollout_config(cfg)


# ---------------------------------------------------------------------------
# Centering math
# ---------------------------------------------------------------------------

VOCAB = 12
IS_OFF = OmegaConf.create({"enable": False})


def is_correction(action: str, lower: float, upper: float):
    return OmegaConf.create(
        {"enable": True, "action": action, "level": "token", "lower_bound": lower, "upper_bound": upper}
    )


def every_token_sampled(q: torch.Tensor, head_ids: torch.Tensor):
    """Rollout terms of VOCAB copies of one position, row y having sampled token y."""
    rollout_head_ids = head_ids.expand(VOCAB, -1)
    rollout_head_log_probs = q.log()[rollout_head_ids]
    rollout_log_probs = q.log()
    return rollout_head_ids, rollout_head_log_probs, rollout_log_probs


def weights_and_residual(is_cfg, logits: torch.Tensor, terms):
    """``compute_centering_coeffs`` of VOCAB copies of one position, from its dense [vocab] logits."""
    head_ids, rollout_head_log_probs, rollout_log_probs = terms
    train_logp = logits.detach().log_softmax(dim=-1)
    return compute_centering_coeffs(
        is_weight_fn(is_cfg),
        train_head_log_probs=train_logp[head_ids.clamp_min(0)],
        rollout_head_log_probs=rollout_head_log_probs,
        train_log_probs=train_logp,
        rollout_log_probs=rollout_log_probs,
        head_mask=head_ids >= 0,
    )


def centered_objective(is_cfg, logits: torch.Tensor, sampled_tokens: torch.Tensor, terms):
    """Per-token ``w_y * log p_y - sum_v sg[c_v] * log p_v`` and ``w_y``, from dense [n, vocab] logits."""
    head_ids, rollout_head_log_probs, rollout_log_probs = terms
    train_all_log_probs = logits.log_softmax(dim=-1)
    train_head_log_probs = train_all_log_probs.gather(-1, head_ids.clamp_min(0))
    train_log_probs = train_all_log_probs.gather(-1, sampled_tokens.unsqueeze(-1)).squeeze(-1)
    head_mask = head_ids >= 0
    objective = compute_centered_log_probs(
        is_weight_fn(is_cfg),
        train_head_log_probs=train_head_log_probs,
        rollout_head_log_probs=rollout_head_log_probs,
        train_log_probs=train_log_probs,
        rollout_log_probs=rollout_log_probs,
        head_mask=head_mask,
    )
    sampled_is_weights, _ = compute_centering_coeffs(
        is_weight_fn(is_cfg),
        train_head_log_probs=train_head_log_probs.detach(),
        rollout_head_log_probs=rollout_head_log_probs,
        train_log_probs=train_log_probs.detach(),
        rollout_log_probs=rollout_log_probs,
        head_mask=head_mask,
    )
    return objective, sampled_is_weights


def tail_matched(head_ids: torch.Tensor, head_probs: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Full distribution with ``head_probs`` on ``head_ids`` and a tail proportional to ``reference``."""
    is_head = torch.zeros(VOCAB, dtype=torch.bool).index_fill_(0, head_ids, True)
    tail = torch.where(is_head, torch.zeros(VOCAB), reference)
    return (tail * (1.0 - head_probs.sum()) / tail.sum()).index_put((head_ids,), head_probs)


@pytest.fixture
def position():
    """One position: trainer logits, a 4-token head, and a sampler distribution whose tail follows p."""
    torch.manual_seed(0)
    logits = torch.randn(VOCAB, dtype=torch.float64, requires_grad=True)
    p = logits.detach().softmax(-1)
    head_ids = torch.tensor([7, 2, 9, 4])
    q = tail_matched(head_ids, torch.tensor([0.35, 0.2, 0.1, 0.05], dtype=torch.float64), p)
    return logits, p, head_ids, q


@pytest.mark.parametrize(
    "is_cfg", [IS_OFF, is_correction("clip", 0.4, 1.2), is_correction("mask", 0.4, 3.0)], ids=["sc", "tis", "mis"]
)
def test_expected_gradient_is_zero_under_constant_reward(position, is_cfg):
    """Sum over y of q_y * grad(centered score of y) vanishes: a constant advantage moves nothing.

    The head ratios p / q are about 0.45, 0.04, 0.46, 0.46 and the tail ratio 2.5, so each rule
    clips or masks some tokens and keeps others.
    """
    logits, _, head_ids, q = position
    terms = every_token_sampled(q, head_ids)
    objective, sampled_is_weights = centered_objective(is_cfg, logits.expand(VOCAB, -1), torch.arange(VOCAB), terms)
    (grad,) = torch.autograd.grad((q * objective).sum(), logits)
    assert torch.allclose(grad, torch.zeros_like(grad), atol=1e-12)
    # The uncentered score does drift, so the check above is not vacuous.
    (plain,) = torch.autograd.grad((q * sampled_is_weights * logits.log_softmax(-1)).sum(), logits)
    assert plain.abs().max() > 1e-3


def test_centering_term_matches_dense_oracle(position):
    """Head residuals reproduce the sum over the whole vocab of q_v * w_v * grad(log p_v)."""
    logits, p, head_ids, q = position
    _, head_prob_residual = weights_and_residual(
        is_correction("clip", 0.4, 1.2), logits, every_token_sampled(q, head_ids)
    )
    train_logp = logits.log_softmax(-1)
    (grad,) = torch.autograd.grad((head_prob_residual[0] * train_logp[head_ids]).sum(), logits, retain_graph=True)
    weights = (p / q).clamp(0.4, 1.2)
    (dense,) = torch.autograd.grad((q * weights * train_logp).sum(), logits)
    assert torch.allclose(grad, dense, atol=1e-12)


@pytest.mark.parametrize("is_cfg", [IS_OFF, is_correction("clip", 0.8, 1.2)], ids=["sc", "tis"])
def test_residual_vanishes_when_trainer_matches_sampler(position, is_cfg):
    logits, p, head_ids, _ = position
    sampled_is_weights, head_prob_residual = weights_and_residual(is_cfg, logits, every_token_sampled(p, head_ids))
    assert torch.allclose(sampled_is_weights, torch.ones_like(sampled_is_weights))
    assert torch.allclose(head_prob_residual, torch.zeros_like(head_prob_residual), atol=1e-12)


def test_unclipped_is_weights_cancel_the_centering_term(position):
    """f(r) = r turns the centering term into sum_v p_v * grad(log p_v), which is zero."""
    logits, _, head_ids, q = position
    _, head_prob_residual = weights_and_residual(
        is_correction("clip", 0.0, 1e9), logits, every_token_sampled(q, head_ids)
    )
    assert torch.allclose(head_prob_residual, torch.zeros_like(head_prob_residual), atol=1e-12)


@pytest.mark.parametrize(
    ("action", "weight"),
    [
        ("clip", lambda r: r.clamp(0.4, 1.2)),
        ("mask", lambda r: torch.where((r >= 0.4) & (r <= 1.2), r, torch.zeros_like(r))),
    ],
)
def test_is_weights_of_sampled_head_and_tail(position, action, weight):
    """Every ratio is the trainer's current p over the sampler's q; the tail uses the mass ratio."""
    logits, p, head_ids, q = position
    terms = every_token_sampled(q, head_ids)
    sampled_is_weights, head_prob_residual = weights_and_residual(is_correction(action, 0.4, 1.2), logits, terms)
    assert torch.allclose(sampled_is_weights, weight(p / q))
    tail_mass_ratio = (1 - q[head_ids].sum()) / (1 - p[head_ids].sum())
    expected = (q * weight(p / q) - tail_mass_ratio * weight(1 / tail_mass_ratio) * p)[head_ids]
    assert torch.allclose(head_prob_residual[0], expected)


@pytest.mark.parametrize("is_cfg", [IS_OFF, is_correction("clip", 0.5, 2.0)], ids=["sc", "tis"])
def test_rows_without_recorded_head_carry_no_centering_term(is_cfg):
    """Non-LLM rows (id -1, log-prob 0.0) give a zero residual and finite gradients."""
    logits = torch.randn(2, VOCAB, requires_grad=True)
    sampled_tokens = torch.tensor([1, 2])
    terms = (torch.full((2, 3), -1), torch.zeros(2, 3), torch.zeros(2))
    objective, sampled_is_weights = centered_objective(is_cfg, logits, sampled_tokens, terms)
    plain = sampled_is_weights * logits.log_softmax(-1).gather(-1, sampled_tokens.unsqueeze(-1)).squeeze(-1)
    assert torch.equal(objective, plain)
    (grad,) = torch.autograd.grad(objective.sum(), logits)
    assert torch.isfinite(grad).all()


def test_masked_out_nonfinite_head_log_probs_preserve_finite_gradients():
    """Unrecorded head slots holding -inf/nan do not poison the centered score or its gradient."""
    logits = torch.randn(2, VOCAB, requires_grad=True)
    train_all_log_probs = logits.log_softmax(-1)
    train_head_log_probs = torch.cat(
        [train_all_log_probs[:, :2], torch.full((2, 1), float("-inf"))], dim=-1
    )
    rollout_head_log_probs = torch.tensor([[-1.0, -2.0, float("-inf")], [float("nan"), float("nan"), float("nan")]])
    head_mask = torch.tensor([[True, True, False], [False, False, False]])
    centered = compute_centered_log_probs(
        is_weight_fn(IS_OFF),
        train_head_log_probs=train_head_log_probs,
        rollout_head_log_probs=rollout_head_log_probs,
        train_log_probs=train_all_log_probs[:, 0],
        rollout_log_probs=torch.zeros(2),
        head_mask=head_mask,
    )
    assert torch.isfinite(centered).all()
    (grad,) = torch.autograd.grad(centered.sum(), logits)
    assert torch.isfinite(grad).all()


def test_score_centering_loss_multiplies_negative_advantage():
    """Per token -A * centered_logp."""
    centered_logp = torch.tensor([-0.35, -0.7], requires_grad=True)
    advantages = torch.tensor([2.0, -1.0])

    (loss,) = score_centering_loss([advantages], [centered_logp])

    assert torch.allclose(loss, torch.tensor([0.7, -0.7]))
    (grad,) = torch.autograd.grad(loss.sum(), centered_logp)
    assert torch.allclose(grad, -advantages)
