"""Unit tests for GSM8K reward."""

from omegaconf import OmegaConf

from coda.reward import create_reward_fn


def _messages(text: str) -> list[dict]:
    return [
        {"role": "user", "content": "Solve"},
        {"role": "assistant", "content": text},
    ]


def test_numeric_value_and_answer_in_dict_label_do_not_crash():
    reward_fn = create_reward_fn(OmegaConf.create({"name": "gsm8k"}))

    # Numeric value/answer are converted to str before extract_ground_truth (no TypeError).
    assert reward_fn(_messages("#### 42"), {"value": 42}, {}).final_reward == 0.0
    assert reward_fn(_messages("#### 0"), {"value": 0}, {}).final_reward == 0.0
    assert reward_fn(_messages("#### 42"), {"answer": 42}, {}).final_reward == 0.0
    assert reward_fn(_messages("#### 3.5"), {"answer": 3.5}, {}).final_reward == 0.0
    # String label with #### still scores 1.0, and empty value falls back to answer.
    assert reward_fn(_messages("#### 42"), {"value": "", "answer": "#### 42"}, {}).final_reward == 1.0
