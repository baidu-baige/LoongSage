"""SWE-bench agent wrapper around mini-swe-agent."""

from __future__ import annotations

import asyncio
import functools
import logging
import os
import platform
import shlex
import threading
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import httpx
import minisweagent
import yaml
from openai import OpenAI
from minisweagent.agents.default import DefaultAgent
from minisweagent.exceptions import FormatError, InterruptAgentFlow
from minisweagent.models import GLOBAL_MODEL_STATS
from minisweagent.models.litellm_model import LitellmModel
from minisweagent.models.utils.retry import retry

from coda.agentflow.agent import BaseAgent, register_agent
from coda.agentflow.sandbox import ExecutionCancelled
from coda.agentflow.utils import CONTEXT_LENGTH_EXCEEDED, require_docker_image
from coda.reward.reward import Reward

logger = logging.getLogger(__name__)

# How long a cancelled attempt waits for its agent thread to reach the next
# cancellation checkpoint. The in-flight command is killed by the watcher, so this
# only has to cover one model call that was already running.
_CANCEL_GRACE_SECONDS = 10.0

# Load swebench.yaml once at module level — contains the complete 7-step workflow
# instance_template (with {{task}} Jinja2 placeholder) and observation_template.
_SWEBENCH_CONFIG_PATH = Path(minisweagent.__file__).parent / "config/benchmarks/swebench.yaml"
_SWEBENCH_CONFIG: dict[str, Any] = yaml.safe_load(_SWEBENCH_CONFIG_PATH.read_text()) or {}


def _disable_litellm_think_extraction() -> bool:
    """Stop litellm from splitting a leading ``<think>...</think>`` out of ``message.content``.

    litellm's response conversion moves such a block into ``reasoning_content`` and leaves only
    the text after it in ``content``. The router stores the raw generation, think block included,
    so the content mini-swe-agent echoes back no longer matches the router's history. The prefix
    check then fails and the router opens a new segment. Replacing the helper with an identity
    keeps ``content`` byte-identical to what the router returned. A response that carries an
    explicit ``reasoning_content`` field is unaffected, since litellm only calls the helper when
    that field is absent.

    Returns True if the patch is active.
    """
    from litellm.litellm_core_utils.prompt_templates import common_utils

    if getattr(common_utils, "_parse_content_for_reasoning", None) is None:
        logger.warning(
            "litellm has no _parse_content_for_reasoning; <think> blocks in message content "
            "may be extracted by litellm and cause router prefix mismatches"
        )
        return False
    common_utils._parse_content_for_reasoning = lambda message_text: (None, message_text)
    return True


_disable_litellm_think_extraction()


@functools.cache
def _shared_http_client(keepalive_seconds: float) -> httpx.Client:
    """Process-wide agent -> router pool, so litellm does not build a client per call."""
    return httpx.Client(
        limits=httpx.Limits(
            max_connections=None, max_keepalive_connections=None, keepalive_expiry=keepalive_seconds
        ),
        timeout=None,
    )


class CodaLitellmModel(LitellmModel):
    """LitellmModel variant that preserves the assistant reply on FormatError."""

    _openai_client: OpenAI | None = None
    http_keepalive_seconds: float  # set by SWEAgent

    def _query(self, messages, **kwargs):
        """Reuse one OpenAI client per model instance over the shared HTTP pool."""
        if self._openai_client is None:
            model_kwargs = self.config.model_kwargs
            self._openai_client = OpenAI(
                api_key=model_kwargs.get("api_key"),
                base_url=model_kwargs["api_base"],
                http_client=_shared_http_client(self.http_keepalive_seconds),
                max_retries=0,
            )
        return super()._query(messages, client=self._openai_client, **kwargs)

    def query(self, messages, **kwargs):
        """Query LiteLLM and preserve the raw assistant message on FormatError."""
        for attempt in retry(logger=logger, abort_exceptions=self.abort_exceptions):
            with attempt:
                response = self._query(self._prepare_messages_for_api(messages), **kwargs)
        cost_output = self._calculate_cost(response)
        GLOBAL_MODEL_STATS.add(cost_output["cost"])
        message = response.choices[0].message.model_dump()
        message["extra"] = {
            "actions": [],
            "response": response.model_dump(),
            **cost_output,
            "timestamp": time.time(),
        }
        try:
            message["extra"]["actions"] = self._parse_actions(response)
        except FormatError as e:
            raise FormatError(message, *e.messages) from e
        return message


def _is_context_length_exceeded_error(exc: BaseException) -> bool:
    """Return True if an agent exception represents Router token-budget exhaustion."""
    response = getattr(exc, "response", None)
    try:
        text = f"{getattr(response, 'text', '')} {exc}"
    except Exception:
        text = str(exc)
    return CONTEXT_LENGTH_EXCEEDED in text or "exhausted" in text


class CodaSandboxEnvironment:
    """mini-swe-agent Environment that delegates shell execution to a CODA SandboxClient.

    Implements the Environment interface expected by mini-swe-agent's DefaultAgent:
    - execute()          — run a bash command and return output dict
    - get_template_vars() — Jinja2 template variables (cwd, platform info)
    - serialize()        — serializable snapshot for logging
    - config.cwd         — working directory attribute accessed by DefaultAgent

    ``shell_prefix``, when non-empty, is prepended to every command inside a
    ``bash -c`` wrapper. Benchmarks whose images need extra setup (e.g. putting a
    testbed virtualenv on ``PATH``) supply it via config; the default is a no-op.
    """

    def __init__(
        self,
        execute: Any,
        cwd: str = "/testbed",
        shell_prefix: str = "",
        cancel_event: threading.Event | None = None,
    ) -> None:
        self._execute = execute
        self._cwd = cwd
        self._shell_prefix = shell_prefix
        self.cmd_timeouts = 0
        self._cancel_event = cancel_event
        # mini-swe-agent accesses env.config.cwd
        self.config = type("_Cfg", (), {"cwd": cwd, "to_dict": lambda s: {"cwd": cwd}})()

    def _check_cancelled(self) -> None:
        """Abort the agent thread when its attempt has been cancelled."""
        if self._cancel_event is not None and self._cancel_event.is_set():
            raise ExecutionCancelled("attempt cancelled")

    def execute(self, action: dict | str, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        """Execute a shell command inside the sandbox pod."""
        from minisweagent.exceptions import Submitted

        self._check_cancelled()
        command = action.get("command", "") if isinstance(action, dict) else action
        if self._shell_prefix:
            command = f"bash -c {shlex.quote(self._shell_prefix + command)}"
        workdir = cwd or self._cwd
        try:
            result = self._execute(command, workdir=workdir, cancel_event=self._cancel_event)
            # A timed-out command returns -1 with no output. Without surfacing the
            # reason the model cannot tell it apart from a command that printed
            # nothing, so it retries the same hung command and each retry burns the
            # full timeout budget.
            output: dict[str, Any] = {
                "output": result.get("stdout", "") + result.get("stderr", ""),
                "returncode": result.get("exit_code", -1),
                "exception_info": result.get("error", "") if result.get("timed_out") else "",
            }
            if result.get("timed_out"):
                self.cmd_timeouts += 1
        except ExecutionCancelled:
            raise
        except Exception as e:
            output = {"output": "", "returncode": -1, "exception_info": str(e)}

        # Detect submission sentinel: the agent runs
        #   echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt
        # The first non-empty line of stdout is the sentinel; everything after is the patch.
        lines = output["output"].lstrip().splitlines(keepends=True)
        if lines and lines[0].strip() == "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" and output["returncode"] == 0:
            submission = "".join(lines[1:])
            raise Submitted({
                "role": "exit",
                "content": submission,
                "extra": {"exit_status": "Submitted", "submission": submission},
            })

        return output

    def get_template_vars(self, **kwargs: Any) -> dict[str, Any]:
        """Return Jinja2 template variables for prompt rendering."""
        return {"cwd": self._cwd, **platform.uname()._asdict(), **kwargs}

    def serialize(self) -> dict[str, Any]:
        """Return a serializable snapshot for trajectory logging."""
        return {"info": {"config": {"environment": {"cwd": self._cwd}}}}


class FormatErrorLimitedAgent(DefaultAgent):
    """DefaultAgent that terminates after N consecutive format errors.

    Prevents training collapse caused by the model repeatedly producing
    empty/garbage responses that never self-correct, filling trajectories
    with thousands of useless tokens.
    """

    def __init__(
        self,
        *args,
        max_consecutive_format_errors: int = 3,
        cancel_event: threading.Event | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.max_consecutive_format_errors = max_consecutive_format_errors
        self._consecutive_format_errors = 0
        self.format_errors = 0
        self._cancel_event = cancel_event

    def run(self, task: str = "", messages: list[dict] | None = None, **kwargs) -> dict:
        """Run the agent loop, optionally resuming an existing message history."""
        self.extra_template_vars |= {"task": task, **kwargs}
        if messages is None:
            self.messages = []
            self.add_messages(
                self.model.format_message(role="system", content=self._render_template(self.config.system_template)),
                self.model.format_message(role="user", content=self._render_template(self.config.instance_template)),
            )
        else:
            self.messages = deepcopy(messages)
            self.n_calls = sum(message.get("role") == "assistant" for message in self.messages)
        while True:
            if self._cancel_event is not None and self._cancel_event.is_set():
                raise ExecutionCancelled("attempt cancelled")
            try:
                self.step()
                self._consecutive_format_errors = 0
            except InterruptAgentFlow as e:
                self.add_messages(*e.messages)
                if any(
                    isinstance(msg, dict) and msg.get("extra", {}).get("interrupt_type") == "FormatError"
                    for msg in e.messages
                ):
                    self.format_errors += 1
                    self._consecutive_format_errors += 1
                    if self._consecutive_format_errors >= self.max_consecutive_format_errors:
                        logger.warning(
                            "Terminating trajectory: %d consecutive format errors",
                            self._consecutive_format_errors,
                        )
                        self.add_messages({
                            "role": "exit",
                            "content": "FormatErrorLimitExceeded",
                            "extra": {"exit_status": "FormatErrorLimitExceeded", "submission": ""},
                        })
                else:
                    self._consecutive_format_errors = 0
            except Exception as e:
                self.handle_uncaught_exception(e)
                raise
            finally:
                self.save(self.config.output_path)
            if self.messages[-1].get("role") == "exit":
                break
        return self.messages[-1].get("extra", {})

    def execute_actions(self, message: dict) -> list[dict]:
        """Execute actions and add a submission reminder near the step limit."""
        outputs = [self.env.execute(action) for action in message.get("extra", {}).get("actions", [])]
        remaining = self.config.step_limit - self.n_calls
        if outputs and 1 <= remaining <= 3:
            outputs[-1]["output"] += (
                f"\n\n[SYSTEM WARNING: Only {remaining} step(s) remaining before forced termination. "
                "You MUST submit your patch NOW using separate commands:\n"
                "  1) git diff HEAD -- path/to/changed/file.py > patch.txt\n"
                "  2) cat patch.txt   (verify)\n"
                "  3) echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt]"
            )
        return self.add_messages(
            *self.model.format_observation_messages(message, outputs, self.get_template_vars())
        )


def agent_metrics(
    *,
    exit_status: str,
    submission: str,
    format_errors: int,
    cmd_timeouts: int,
) -> dict[str, int | float]:
    """Per-attempt mini-swe metrics keyed ``metric/<reduction>/<name>``.

    Each flag is 0/1 and each counter is this attempt's count. Integer ``sum`` keys
    report totals over the step (``rollout/swe_submitted_sum`` = trajectories submitted
    this step; ``rollout/swe_cmd_timeouts_sum`` = command timeouts across trajectories).
    Float ``mean`` keys report exit-status rates.
    """
    submitted = exit_status == "Submitted"
    return {
        "metric/sum/swe_submitted": int(submitted),
        "metric/sum/swe_empty_patch": int(submitted and not submission.strip()),
        "metric/sum/swe_format_errors": int(format_errors),
        "metric/sum/swe_cmd_timeouts": int(cmd_timeouts),
        "metric/mean/swe_step_limit": float(exit_status == "LimitsExceeded"),
        "metric/mean/swe_format_error_limit": float(exit_status == "FormatErrorLimitExceeded"),
        "metric/mean/swe_context_exceeded": float(exit_status == CONTEXT_LENGTH_EXCEEDED),
    }


@register_agent("mini-swe")
class SWEAgent(BaseAgent):
    """SWE-bench agent: wraps mini-swe-agent DefaultAgent with a sandbox.

    Uses mini-swe-agent's bundled swebench.yaml config verbatim — system_template,
    instance_template (with full 7-step workflow), and observation_template — so the
    model receives correct submission instructions without any manual overrides.

    Common AgentFlow parameters come from BaseAgent. SWE-specific config includes
    step_limit, request_timeout, max_consecutive_format_errors, and shell_prefix.
    """

    def __init__(
        self,
        router_url: str,
        http_keepalive_seconds: float,
        step_limit: int = 100,
        max_response_len_per_trajectory: int = 0,
        request_timeout: int = 300,
        max_consecutive_format_errors: int = 3,
        shell_prefix: str = "",
        **_ignored: Any,
    ) -> None:
        super().__init__(
            router_url,
            max_response_len_per_trajectory=max_response_len_per_trajectory,
            **_ignored,
        )
        if self.sandbox_client is None:
            raise ValueError("mini-swe agent requires data_source.sandbox")
        self.http_keepalive_seconds = http_keepalive_seconds
        self.step_limit = step_limit
        self.request_timeout = request_timeout
        self.max_consecutive_format_errors = max_consecutive_format_errors
        self.shell_prefix = shell_prefix
        logger.info(
            "SWEAgent initialized: router_url=%s step_limit=%d "
            "max_response_len_per_trajectory=%d max_consecutive_format_errors=%d",
            router_url,
            step_limit,
            self.max_response_len_per_trajectory,
            max_consecutive_format_errors,
        )

    async def run_trajectory(self, trajectory: Any) -> Reward:
        """Run one SWE-bench trajectory inside a sandbox."""
        from minisweagent.models import get_model

        if not isinstance(trajectory, dict):
            raise TypeError(f"SWEAgent expects a dict trajectory, got {type(trajectory).__name__}")

        metadata = trajectory.get("metadata") or {}
        prompt = trajectory.get("prompt", "")

        # An assistant turn is the authoritative signal that AgentFlow is
        # resuming an existing conversation rather than starting from a
        # dataset-provided [system, user] prompt.
        resume_messages = (
            deepcopy(prompt)
            if isinstance(prompt, list)
            and any(isinstance(m, dict) and m.get("role") == "assistant" for m in prompt)
            else None
        )
        if isinstance(prompt, str):
            problem_statement = prompt
        elif isinstance(prompt, list):
            problem_statement = next(
                (m.get("content", "") for m in prompt if isinstance(m, dict) and m.get("role") == "user"),
                str(prompt),
            )
        else:
            problem_statement = str(prompt)

        cwd = str(metadata.get("repo_path", "/testbed"))
        if self.sandbox_id is None:
            self.sandbox_id = await asyncio.to_thread(
                self.sandbox_client.create, image=require_docker_image(metadata)
            )
        execute = lambda command, **kwargs: self.sandbox_client.execute(self.sandbox_id, command, **kwargs)

        # Build agent config from swebench.yaml — only override step_limit.
        # Crucially, instance_template is left intact so DefaultAgent renders
        # {{task}} → problem_statement via Jinja2, preserving the full workflow.
        agent_cfg = deepcopy(_SWEBENCH_CONFIG.get("agent") or {})
        agent_cfg["step_limit"] = self.step_limit

        # Build model config pointing to the coda SGLang router.
        model_cfg = deepcopy(_SWEBENCH_CONFIG.get("model") or {})
        model_cfg.update({
            "model_name": "openai/default",
            "model_class": "coda.agentflow.agent.swe.mini_swe_agent.CodaLitellmModel",
            "cost_tracking": "ignore_errors",
            "model_kwargs": {
                **(model_cfg.get("model_kwargs") or {}),
                "api_base": f"{self.router_url}/v1",
                "api_key": "not-needed",
                "max_tokens": self.max_response_len_per_trajectory,
                "timeout": self.request_timeout,
                "drop_params": True,
                "num_retries": 0,  # disable litellm/OpenAI SDK retry to prevent
                # history prefix mismatch on network retry
            },
        })
        os.environ.setdefault(
            "MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT", "1"
        )  # disable tenacity retry for same reason as num_retries=0

        cancel_event = threading.Event()
        env = CodaSandboxEnvironment(
            execute, cwd=cwd, shell_prefix=self.shell_prefix, cancel_event=cancel_event
        )

        model = get_model(config=model_cfg)
        model.http_keepalive_seconds = self.http_keepalive_seconds
        agent = FormatErrorLimitedAgent(
            model, env,
            max_consecutive_format_errors=self.max_consecutive_format_errors,
            cancel_event=cancel_event,
            **agent_cfg,
        )
        run_future = asyncio.ensure_future(
            asyncio.to_thread(agent.run, task=problem_statement, messages=resume_messages)
        )
        # A cancelled attempt that outlives the grace period leaves this future
        # unawaited; consume its result so asyncio does not warn about it.
        run_future.add_done_callback(lambda future: future.cancelled() or future.exception())
        try:
            result = await asyncio.shield(run_future)
        except asyncio.CancelledError:
            # A cancelled attempt must not pin the worker actor: the loop checkpoint
            # stops the agent thread at its next step and cancel_event kills the
            # in-flight sandbox command, so this wait only has to cover one model call.
            cancel_event.set()
            await asyncio.wait({run_future}, timeout=_CANCEL_GRACE_SECONDS)
            if not run_future.done():
                logger.warning(
                    "SWEAgent: cancelled agent thread still running after %.0fs", _CANCEL_GRACE_SECONDS
                )
            raise
        except Exception as e:
            if _is_context_length_exceeded_error(e):
                logger.warning(
                    "SWEAgent: token budget exhausted: %s",
                    getattr(getattr(e, "response", None), "text", str(e)),
                )
                result = {"exit_status": CONTEXT_LENGTH_EXCEEDED, "submission": ""}
            else:
                logger.warning("SWEAgent: agent.run raised %s: %s", type(e).__name__, e)
                raise
        messages: list[dict] = agent.messages
        exit_status = result.get("exit_status", "unknown") if isinstance(result, dict) else str(result)
        n_steps = sum(1 for m in messages if m.get("role") == "assistant")
        logger.info(
            "mini-swe-agent done: instance=%s exit=%s steps=%d",
            metadata.get("instance_id", "?"), exit_status, n_steps,
        )
        submission = result.get("submission", "") if isinstance(result, dict) else ""
        metrics = agent_metrics(
            exit_status=exit_status,
            submission=submission if isinstance(submission, str) else "",
            format_errors=agent.format_errors,
            cmd_timeouts=env.cmd_timeouts,
        )
        reward = await asyncio.to_thread(
            self.reward_fn,
            messages,
            trajectory.get("label", ""),
            {**metadata, "sandbox_client": self.sandbox_client, "sandbox_id": self.sandbox_id},
        )
        # Reward keys win on collision; agent counters still ride along otherwise.
        reward.extra_info = {**metrics, **reward.extra_info}
        return reward
