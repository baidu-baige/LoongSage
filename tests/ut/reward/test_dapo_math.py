"""Unit tests for DAPO Math reward and utilities."""

from omegaconf import OmegaConf

from coda.reward import create_reward_fn
from coda.reward.functions.dapo_math_util import is_correct_strict_box


def _messages(text: str) -> list[dict]:
    return [
        {"role": "user", "content": "Solve"},
        {"role": "assistant", "content": text},
    ]


def test_missing_loss_masks_when_overlong_penalty_disabled():
    reward_fn = create_reward_fn(OmegaConf.create({"name": "dapo_math", "overlong_penalty_length": 0}))
    reward = reward_fn(_messages("Answer: 42"), {"ground_truth": "42"}, {})
    assert reward.final_reward == 1.0
    assert reward.is_correct is True


def test_missing_max_tokens_when_overlong_penalty_enabled():
    reward_fn = create_reward_fn(OmegaConf.create({"name": "dapo_math", "overlong_penalty_length": 100}))
    reward = reward_fn(_messages("Answer: 42"), {"ground_truth": "42"}, {"loss_masks": [1] * 500})
    assert reward.final_reward == 1.0
    assert reward.is_correct is True


def test_non_dict_or_empty_label_returns_invalid_zero():
    reward_fn = create_reward_fn(OmegaConf.create({"name": "dapo_math"}))
    for bad_label in (None, "", {}, [], 123):
        reward = reward_fn(_messages("Answer: 42"), bad_label, {})
        assert reward.final_reward == 0.0
        assert reward.is_valid is False
        assert reward.is_correct is False


def test_is_correct_strict_box_clamps_negative_pause_slice_index():
    # pause_tokens_index[-1] < 100 previously produced a negative slice index,
    # slicing from the end and missing a boxed answer near the beginning.
    pred = "\\boxed{42}" + " " * 120
    score, extracted = is_correct_strict_box(pred, "42", pause_tokens_index=[1, 2, 3, 20])
    assert score == 1
    assert extracted == "42"
