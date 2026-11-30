"""Unit tests for the mini-swe agent's litellm think-extraction patch."""

import pytest

pytest.importorskip("minisweagent")
litellm = pytest.importorskip("litellm")

from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (  # noqa: E402
    convert_to_model_response_object,
)

import coda.agentflow.agent.swe.mini_swe_agent  # noqa: E402,F401  (applies the patch on import)


def _convert(message: dict) -> litellm.Message:
    raw = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": "default",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", **message}}],
    }
    response = convert_to_model_response_object(
        response_object=raw,
        model_response_object=litellm.ModelResponse(),
        response_type="completion",
    )
    return response.choices[0].message


def test_leading_think_block_stays_in_content():
    content = "<think>plan the fix</think>\n\nTHOUGHT: run the tests"
    message = _convert({"content": content})
    assert message.content == content
    assert not getattr(message, "reasoning_content", None)
    assert message.model_dump()["content"] == content


def test_explicit_reasoning_content_is_kept():
    message = _convert({"content": "THOUGHT: run the tests", "reasoning_content": "plan the fix"})
    assert message.content == "THOUGHT: run the tests"
    assert message.reasoning_content == "plan the fix"


def test_plain_content_unchanged():
    message = _convert({"content": "THOUGHT: run the tests"})
    assert message.content == "THOUGHT: run the tests"


def _env(result: dict):
    from coda.agentflow.agent.swe.mini_swe_agent import CodaSandboxEnvironment

    return CodaSandboxEnvironment(lambda command, **kwargs: result, cwd="/testbed")


def test_timed_out_command_is_reported_to_the_model():
    output = _env({
        "stdout": "", "stderr": "", "exit_code": -1, "success": False,
        "timed_out": True, "error": "Command timed out after 600s",
    }).execute("python -c 'while True: pass'")

    assert output["exception_info"] == "Command timed out after 600s"
    assert output["returncode"] == -1


def test_outer_timeout_with_partial_output_still_reports_timeout(monkeypatch):
    """Regression: bytes stdout from TimeoutExpired used to raise TypeError and hide the reason."""
    import subprocess

    from coda.agentflow.agent.swe.mini_swe_agent import CodaSandboxEnvironment
    from coda.agentflow.sandbox.docker_sandbox import DockerSandboxClient

    def raise_timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="exec", timeout=1, output=b"partial\n")

    monkeypatch.setattr(subprocess, "run", raise_timeout)
    client = DockerSandboxClient.from_config({"command_exec_timeout_seconds": 1})
    env = CodaSandboxEnvironment(lambda command, **kwargs: client.execute("sandbox-1", command, **kwargs))

    output = env.execute("sleep 999")

    assert output["exception_info"] == "Command timed out after 1s"
    assert output["output"] == "partial\n"


def test_normal_command_carries_no_exception_info():
    output = _env({
        "stdout": "ok\n", "stderr": "", "exit_code": 0, "success": True,
        "timed_out": False, "error": "",
    }).execute("echo ok")

    assert output == {"output": "ok\n", "returncode": 0, "exception_info": ""}


def test_sandbox_client_without_timeout_keys_still_works():
    """Custom sandbox backends may omit the optional keys."""
    output = _env({"stdout": "", "stderr": "", "exit_code": -1, "success": False}).execute("ls")

    assert output["exception_info"] == ""


def test_timeout_renders_as_exception_tag_in_the_observation():
    """Render with the swebench.yaml observation template the agent uses at runtime."""
    import jinja2

    from coda.agentflow.agent.swe.mini_swe_agent import _SWEBENCH_CONFIG

    output = _env({
        "stdout": "", "stderr": "", "exit_code": -1, "success": False,
        "timed_out": True, "error": "Command timed out after 600s",
    }).execute("python -c 'while True: pass'")

    rendered = jinja2.Template(_SWEBENCH_CONFIG["model"]["observation_template"]).render(output=output)

    assert "<exception>Command timed out after 600s</exception>" in rendered


# trajectory metrics
def test_command_timeouts_are_counted():
    from coda.agentflow.agent.swe.mini_swe_agent import CodaSandboxEnvironment

    calls = iter([
        {"stdout": "", "stderr": "", "exit_code": -1, "timed_out": True, "error": "Command timed out after 600s"},
        {"stdout": "ok\n", "stderr": "", "exit_code": 0, "timed_out": False, "error": ""},
        {"stdout": "", "stderr": "", "exit_code": -1, "timed_out": True, "error": "Command timed out after 600s"},
    ])
    env = CodaSandboxEnvironment(lambda command, **kwargs: next(calls))

    env.execute("python -c 'while True: pass'")
    env.execute("echo ok")
    env.execute("sleep 999")

    assert env.cmd_timeouts == 2


def test_format_errors_count_total_not_consecutive_streak():
    """A non-format interrupt resets the streak, but the reported total keeps growing."""
    from minisweagent.exceptions import InterruptAgentFlow

    from coda.agentflow.agent.swe.mini_swe_agent import FormatErrorLimitedAgent

    agent = FormatErrorLimitedAgent.__new__(FormatErrorLimitedAgent)
    agent.max_consecutive_format_errors = 3
    agent._consecutive_format_errors = 0
    agent.format_errors = 0
    agent.save = lambda path: None

    events = [
        InterruptAgentFlow({"role": "user", "extra": {"interrupt_type": "FormatError"}}),
        InterruptAgentFlow({"role": "user", "extra": {"interrupt_type": "FormatError"}}),
        InterruptAgentFlow({"role": "user", "extra": {"interrupt_type": "LimitsExceeded"}}),
        InterruptAgentFlow({"role": "user", "extra": {"interrupt_type": "FormatError"}}),
    ]
    # Drive the real except-branch through a stub step that raises each event in turn.
    calls = {"n": 0}

    def step():
        calls["n"] += 1
        raise events[calls["n"] - 1]

    agent.step = step
    agent.extra_template_vars = {}
    agent.model = type("M", (), {"format_message": staticmethod(lambda **kw: kw)})()
    agent.config = type("C", (), {
        "system_template": "", "instance_template": "", "output_path": None, "step_limit": 10,
    })()
    agent._render_template = lambda template: template
    agent.n_calls = 0
    agent.handle_uncaught_exception = lambda e: None

    # The opening turns call add_messages before the loop; end the run right after
    # the fourth step, which is the format error after the reset.
    def add_messages(*msgs):
        agent.messages.extend(msgs)
        if calls["n"] == len(events):
            agent.messages.append({"role": "exit", "extra": {"exit_status": "Submitted", "submission": "diff"}})

    agent.add_messages = add_messages
    agent.run(task="fix the bug")

    assert agent.format_errors == 3
    assert agent._consecutive_format_errors == 1
    assert not any(
        isinstance(m, dict) and m.get("extra", {}).get("exit_status") == "FormatErrorLimitExceeded"
        for m in agent.messages
    )


@pytest.mark.parametrize(
    ("exit_status", "submission", "expected"),
    [
        ("Submitted", "diff --git a/a.py b/a.py\n", {
            "metric/mean/swe_submitted": 1.0,
            "metric/mean/swe_empty_patch": 0.0,
            "metric/mean/swe_format_errors": 2.0,
            "metric/mean/swe_cmd_timeouts": 0.0,
            "metric/mean/swe_step_limit": 0.0,
            "metric/mean/swe_format_error_limit": 0.0,
            "metric/mean/swe_context_exceeded": 0.0,
        }),
        ("Submitted", "   \n", {
            "metric/mean/swe_submitted": 1.0,
            "metric/mean/swe_empty_patch": 1.0,
        }),
        ("LimitsExceeded", "", {
            "metric/mean/swe_submitted": 0.0,
            "metric/mean/swe_step_limit": 1.0,
            "metric/mean/swe_context_exceeded": 0.0,
        }),
        ("FormatErrorLimitExceeded", "", {
            "metric/mean/swe_submitted": 0.0,
            "metric/mean/swe_format_errors": 2.0,
            "metric/mean/swe_format_error_limit": 1.0,
            "metric/mean/swe_step_limit": 0.0,
        }),
        ("context_length_exceeded", "", {
            "metric/mean/swe_submitted": 0.0,
            "metric/mean/swe_context_exceeded": 1.0,
            "metric/mean/swe_step_limit": 0.0,
        }),
    ],
)
def test_agent_metrics_map_exit_status(exit_status, submission, expected):
    from coda.agentflow.agent.swe.mini_swe_agent import agent_metrics

    metrics = agent_metrics(
        exit_status=exit_status,
        submission=submission,
        format_errors=2,
        cmd_timeouts=0,
    )

    for key, value in expected.items():
        assert metrics[key] == value
    # Non-metric bookkeeping must not leak into the logger payload.
    assert all(key.startswith("metric/") for key in metrics)


def test_run_trajectory_merges_agent_metrics_under_reward_keys(monkeypatch):
    """Reward extra_info wins on collision; agent metrics still land in the result."""
    import asyncio

    from coda.agentflow.agent.swe import mini_swe_agent as mod
    from coda.reward.reward import Reward

    class _Agent:
        messages = [{"role": "assistant"}, {"role": "exit"}]
        format_errors = 1

        def run(self, task="", messages=None, **kwargs):
            return {"exit_status": "Submitted", "submission": ""}

    class _Env:
        cmd_timeouts = 4

        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(mod, "FormatErrorLimitedAgent", lambda *a, **k: _Agent())
    monkeypatch.setattr(mod, "CodaSandboxEnvironment", _Env)
    # get_model is imported inside run_trajectory, so patch it at its source.
    import minisweagent.models as models
    monkeypatch.setattr(models, "get_model", lambda config: object())

    captured = {}

    def reward_fn(messages, label, context):
        captured["context_has_sandbox"] = "sandbox_client" in context
        return Reward(
            final_reward=0.0,
            extra_info={"metric/mean/swe_submitted": 9.0, "reason": "tests_failed"},
        )

    agent = mod.SWEAgent.__new__(mod.SWEAgent)
    agent.sandbox_client = object()
    agent.sandbox_id = "sbx"
    agent.router_url = "http://router"
    agent.step_limit = 5
    agent.request_timeout = 30
    agent.max_consecutive_format_errors = 3
    agent.shell_prefix = ""
    agent.max_response_len_per_trajectory = 128
    agent.reward_fn = reward_fn

    reward = asyncio.run(agent.run_trajectory({
        "prompt": "fix the bug",
        "label": "",
        "metadata": {"repo_path": "/testbed", "instance_id": "inst"},
    }))

    assert captured["context_has_sandbox"] is True
    # Reward keys override colliding agent metrics.
    assert reward.extra_info["metric/mean/swe_submitted"] == 9.0
    assert reward.extra_info["reason"] == "tests_failed"
    assert reward.extra_info["metric/mean/swe_empty_patch"] == 1.0
    assert reward.extra_info["metric/mean/swe_format_errors"] == 1.0
    assert reward.extra_info["metric/mean/swe_cmd_timeouts"] == 4.0
    assert reward.extra_info["metric/mean/swe_step_limit"] == 0.0
    assert reward.extra_info["metric/mean/swe_format_error_limit"] == 0.0
    assert reward.extra_info["metric/mean/swe_context_exceeded"] == 0.0


def test_agent_metrics_reduce_to_issue_key_names():
    """Keys must survive reduce_metadata_metrics as ``swe_*_mean`` (no stray ``sum/``)."""
    from coda.agentflow.agent.swe.mini_swe_agent import agent_metrics
    from coda.utils.eval_utils import metadata_metrics, reduce_metadata_metrics

    trajs = [
        agent_metrics(exit_status="Submitted", submission="diff", format_errors=0, cmd_timeouts=1),
        agent_metrics(exit_status="Submitted", submission="  ", format_errors=2, cmd_timeouts=0),
        agent_metrics(exit_status="LimitsExceeded", submission="", format_errors=1, cmd_timeouts=0),
        agent_metrics(exit_status="context_length_exceeded", submission="", format_errors=0, cmd_timeouts=3),
        agent_metrics(exit_status="FormatErrorLimitExceeded", submission="", format_errors=3, cmd_timeouts=0),
    ]
    values_by_spec: dict[str, list[float]] = {}
    for m in trajs:
        for spec, value in metadata_metrics(m).items():
            values_by_spec.setdefault(spec, []).append(value)

    assert reduce_metadata_metrics(values_by_spec) == pytest.approx({
        "swe_submitted_mean": 2 / 5,
        "swe_empty_patch_mean": 1 / 5,
        "swe_format_errors_mean": 6 / 5,
        "swe_cmd_timeouts_mean": 4 / 5,
        "swe_step_limit_mean": 1 / 5,
        "swe_format_error_limit_mean": 1 / 5,
        "swe_context_exceeded_mean": 1 / 5,
    })
