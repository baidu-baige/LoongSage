"""Unit tests for RLCD2 edge cases (reward tau_tokens clamping and build_rlcd2_data noul soft-label remapping)."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import types
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_module(name: str, rel_path: str, stubs: dict[str, types.ModuleType], env: dict[str, str] | None = None):
    """Load a module from file with temporary sys.modules stubs and env vars."""
    saved_modules = {k: sys.modules.get(k) for k in stubs}
    saved_env = {k: os.environ.get(k) for k in (env or {})}
    saved_path = list(sys.path)
    try:
        sys.modules.update(stubs)
        if env:
            os.environ.update(env)
        spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path[:] = saved_path
        for k, v in saved_modules.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@pytest.fixture(scope="module")
def rlcd2_reward_mod():
    """Load coda.custom.rlcd2.reward without requiring ray/heavy agentflow dependencies."""
    agent_mod = types.ModuleType("coda.agentflow.agent")
    agent_mod.register_agent = lambda _name: (lambda cls: cls)
    base_agent_mod = types.ModuleType("coda.agentflow.agent.base_agent")
    base_agent_mod.BaseAgent = type("BaseAgent", (), {})
    agentflow_mod = types.ModuleType("coda.agentflow")

    reward_pkg = types.ModuleType("coda.reward")
    reward_pkg.register_reward = lambda _name: (lambda cls: cls)

    reward_dataclass_mod = _load_module("coda.reward.reward", "coda/reward/reward.py", {"coda.reward": reward_pkg})
    reward_base_mod = _load_module(
        "coda.reward.base",
        "coda/reward/base.py",
        {"coda.reward": reward_pkg, "coda.reward.reward": reward_dataclass_mod},
    )

    stubs = {
        "coda.agentflow": agentflow_mod,
        "coda.agentflow.agent": agent_mod,
        "coda.agentflow.agent.base_agent": base_agent_mod,
        "coda.reward": reward_pkg,
        "coda.reward.base": reward_base_mod,
        "coda.reward.reward": reward_dataclass_mod,
    }
    return _load_module("coda.custom.rlcd2.reward", "coda/custom/rlcd2/reward.py", stubs)


@pytest.fixture(scope="module")
def build_data_mod(tmp_path_factory):
    """Load coda.custom.rlcd2.tools.build_rlcd2_data with stubbed external inference/transformers deps."""
    infer_dir = tmp_path_factory.mktemp("infer")

    startlux_pkg = types.ModuleType("startlux_decide")
    prompt_mod = types.ModuleType("startlux_decide.prompt")
    prompt_mod.MAX_OPTIONS = 26
    prompt_mod.check_tokenizer = lambda *a, **kw: None
    prompt_mod.count_tokens = lambda *a, **kw: 0
    prompt_mod.from_systemone = lambda *a, **kw: {}
    prompt_mod.messages = lambda *a, **kw: []
    prompt_mod.plain_prompt = lambda *a, **kw: ""
    prompt_mod.think_prompt = lambda *a, **kw: ""

    transformers_mod = types.ModuleType("transformers")
    transformers_mod.AutoTokenizer = object()

    stubs = {
        "startlux_decide": startlux_pkg,
        "startlux_decide.prompt": prompt_mod,
        "transformers": transformers_mod,
    }
    return _load_module(
        "coda.custom.rlcd2.tools.build_rlcd2_data",
        "coda/custom/rlcd2/tools/build_rlcd2_data.py",
        stubs,
        env={"RLCD2_INFER_DIR": str(infer_dir)},
    )


def _make_reward(rlcd2_reward_mod, tmp_path: Path):
    (tmp_path / "decision_config.json").write_text(
        json.dumps({
            "letter_token_ids": [65, 66],
            "temperature_by_type": {"choice": 1.0, "noul": 1.0},
        })
    )
    return rlcd2_reward_mod.RLCD2Reward({
        "model_path": str(tmp_path),
        "scorer_urls": "http://127.0.0.1:9999",
    })


@pytest.mark.parametrize(
    ("completion_tokens", "finish_reason", "expected_tau", "expected_closed"),
    [
        (0, "stop", 0.0, 1.0),
        (0, None, 0.0, 1.0),
        (1, "stop", 0.0, 1.0),
        (0, "length", 0.0, 0.0),
        (5, "stop", 4.0, 1.0),
    ],
)
async def test_score_thought_clamps_tau_tokens_for_empty_outputs(
    rlcd2_reward_mod, tmp_path, completion_tokens, finish_reason, expected_tau, expected_closed
):
    reward_fn = _make_reward(rlcd2_reward_mod, tmp_path)
    label = {"type": "noul", "k": 2, "target": [1.0, 0.0], "p0": [0.6, 0.4], "think_base": "Q\n<think>\n"}

    res = await reward_fn.score_thought(label, "", completion_tokens, finish_reason)

    assert res.final_reward == 0.0
    assert res.is_correct is False
    assert res.extra_info["metric/mean/rlcd2_tau_tokens"] == expected_tau
    assert res.extra_info["metric/mean/rlcd2_closed"] == expected_closed
    assert res.extra_info["metric/mean/rlcd2_empty"] == 1.0


async def test_score_thought_non_empty_calls_scorer(rlcd2_reward_mod, tmp_path):
    reward_fn = _make_reward(rlcd2_reward_mod, tmp_path)
    reward_fn.scorer.read = AsyncMock(return_value=[0.9, 0.1])
    label = {"type": "noul", "k": 2, "target": [1.0, 0.0], "p0": [0.4, 0.6], "think_base": "Q\n<think>\n"}

    res = await reward_fn.score_thought(label, "reasoning", 10, "stop")

    reward_fn.scorer.read.assert_awaited_once()
    assert res.is_correct is True
    assert res.extra_info["metric/mean/rlcd2_tau_tokens"] == 9.0
    assert res.extra_info["metric/mean/rlcd2_empty"] == 0.0


@pytest.mark.parametrize(
    ("soft", "expected"),
    [
        ({"yes": 0.75, "no": 0.25}, [0.75, 0.25]),
        ({"Yes": 3, "NO": 1}, [0.75, 0.25]),
        ({"true": 0.2, "false": 0.8}, [0.2, 0.8]),
        ({"yes": 0.0, "no": 0.0}, None),
    ],
)
def test_target_vector_noul_soft_remaps_yes_no(build_data_mod, soft, expected):
    result = build_data_mod.target_vector({"soft": soft}, ["true", "false"], "noul")
    if expected is None:
        assert result is None
    else:
        assert result == pytest.approx(expected)


def test_target_vector_noul_gold_remaps_yes_no(build_data_mod):
    assert build_data_mod.target_vector({"gold": "yes"}, ["true", "false"], "noul") == [1.0, 0.0]
    assert build_data_mod.target_vector({"gold": "NO"}, ["true", "false"], "noul") == [0.0, 1.0]
    assert build_data_mod.target_vector({"gold": "maybe"}, ["true", "false"], "noul") is None


def test_target_vector_choice_does_not_remap_yes_no(build_data_mod):
    assert build_data_mod.target_vector({"soft": {"yes": 2, "no": 6}}, ["yes", "no"], "choice") == pytest.approx(
        [0.25, 0.75]
    )
    assert build_data_mod.target_vector({"soft": {"yes": 2, "no": 6}}, ["true", "false"], "choice") is None
