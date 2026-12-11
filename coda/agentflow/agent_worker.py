"""Out-of-process agent execution.

Agent work (request building, jinja rendering, json/pydantic serialization) is pure
Python and runs under the driver's GIL, so rollout throughput saturates no matter how
many trajectories are in flight. This module moves one attempt's
``agent.run_trajectory`` into a Ray actor so that work runs in parallel across processes.

The driver keeps everything that needs its own in-process state: the router (and the
trajectory store the router writes into), retries, sandbox lifetime and trajectory dumps.
A worker only needs plain data plus HTTP access to the router and the sandbox backend.
"""

from __future__ import annotations

import asyncio
import logging
import os
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import ray

from coda.agentflow.agent import get_agent_class
from coda.agentflow.sandbox import create_sandbox_client
from coda.agentflow.sandbox.base import RUN_ID
from coda.reward import create_reward_fn
from coda.reward.reward import Reward

logger = logging.getLogger(__name__)

# Ray actors do not inherit the driver environment, so entries a worker needs are
# forwarded through runtime_env. PYTHONPATH is forwarded because workers import the
# same tree as the driver.
_FORWARDED_ENV_KEYS = ("PYTHONPATH",)
_CANCEL_TIMEOUT_SECONDS = 60.0


@dataclass
class AttemptRequest:
    """Inputs for one multi-turn attempt, as plain picklable data."""

    ds_index: int
    trajectory_id: str
    attempt_id: int
    payload: dict[str, Any]
    # Per-attempt agent constructor kwargs, the same dict the driver passes in-process
    # (router_url, max_response_len_per_trajectory, ...), so both paths stay in sync.
    agent_kwargs: dict[str, Any]
    sandbox_id: str | None = None


@dataclass
class AttemptResult:
    """Outcome of one attempt. ``error`` set means the attempt failed."""

    reward: Reward | None = None
    sandbox_id: str | None = None
    error: str | None = None


@dataclass
class DataSourceContext:
    """Per-data-source objects rebuilt from config by the driver or a worker."""

    agent_class: Any | None
    reward_fn: Any
    sandbox_client: Any
    agent_cfg: dict[str, Any] = field(default_factory=dict)


def build_data_source_context(ds_cfg: Any, *, run_id: str | None = None) -> DataSourceContext:
    """Build a data source's agent class, reward function and sandbox client.

    The driver and each worker build these from the same config instead of pickling
    driver-owned instances: sandbox clients and reward functions are stateless (a few
    strings plus lazily created HTTP calls), so rebuilding is cheaper and safer. One
    helper keeps the two paths from drifting when a config field is added.

    ``run_id`` overrides the label the client stamps on the sandboxes it creates, so
    an agent worker labels them with the driver's id.
    """
    agent_cfg = dict(ds_cfg.agent)
    sandbox_config = dict(ds_cfg.sandbox)
    sandbox_config.pop("max_concurrency")
    if run_id is not None:
        sandbox_config["run_id"] = run_id
    agent_name = agent_cfg.get("name")
    return DataSourceContext(
        agent_class=get_agent_class(agent_name) if agent_name else None,
        reward_fn=create_reward_fn(ds_cfg.reward),
        sandbox_client=create_sandbox_client(sandbox_config),
        agent_cfg=agent_cfg,
    )


def forwarded_env_vars() -> dict[str, str]:
    """Return the driver environment entries workers need."""
    return {k: os.environ[k] for k in _FORWARDED_ENV_KEYS if k in os.environ}


class AgentWorker:
    """Runs agent attempts for one or more data sources.

    Built as a Ray actor by :class:`AgentWorkerPool`. Per-data-source objects are
    rebuilt here from config rather than shipped from the driver: sandbox clients and
    reward functions are stateless (a few strings plus lazily created HTTP calls), so
    rebuilding is cheaper and safer than pickling driver-owned instances.
    """

    def __init__(self, ds_configs: dict[int, Any], max_concurrency: int, run_id: str) -> None:
        # Registries are per-process: this Ray actor resolves agent, reward and
        # sandbox names itself, so user extensions have to be loaded here too and
        # not only in the driver entry point.
        import coda.custom  # noqa: F401,PLC0415
        self._ds_configs = ds_configs
        self._contexts: dict[int, DataSourceContext] = {}
        self._max_concurrency = int(max_concurrency)
        # The driver's run id: sandboxes created here must carry the label the
        # driver's exit-time sweep looks for. Required, since this process's own
        # RUN_ID would be a different one.
        self._run_id = run_id
        self._executor_expanded = False

    def _context(self, ds_index: int) -> DataSourceContext:
        """Return (and cache) the agent class, reward function and sandbox client."""
        if (context := self._contexts.get(ds_index)) is not None:
            return context
        context = build_data_source_context(self._ds_configs[ds_index], run_id=self._run_id)
        self._contexts[ds_index] = context
        return context

    async def run_attempt(self, request: AttemptRequest) -> AttemptResult:
        """Execute one attempt and return its reward, or the failure as a string.

        Exceptions become ``AttemptResult.error`` because the driver's retry loop only
        logs the message and retries; it never branches on the exception type. Agent-level
        signals (format errors, context-length exhaustion) are handled inside the agent,
        in this process. ``CancelledError`` propagates after ``agent.close()`` so the
        driver sees the cancellation it requested.
        """
        if not self._executor_expanded:
            # Agents run their sync work through asyncio.to_thread; size the pool to this
            # worker's share of trajectories instead of the driver's global pool.
            asyncio.get_running_loop().set_default_executor(
                ThreadPoolExecutor(max_workers=self._max_concurrency)
            )
            self._executor_expanded = True

        context = self._context(request.ds_index)
        agent = None
        try:
            agent = context.agent_class(
                **request.agent_kwargs,
                **context.agent_cfg,
                reward_fn=context.reward_fn,
                sandbox_client=context.sandbox_client,
                sandbox_id=request.sandbox_id,
            )
            reward = await agent.run_trajectory(request.payload)
            return AttemptResult(reward=reward, sandbox_id=agent.sandbox_id)
        except asyncio.CancelledError:
            # The driver only knows the sandbox it passed in, so a sandbox the agent
            # created here would otherwise never be deleted.
            own_sandbox = getattr(agent, "sandbox_id", None) if request.sandbox_id is None else None
            if own_sandbox is not None and context.sandbox_client is not None:
                try:
                    await asyncio.shield(asyncio.to_thread(context.sandbox_client.delete, own_sandbox))
                except Exception as exc:
                    logger.warning("[agent-worker] delete %s after cancel failed: %s", own_sandbox, exc)
            raise
        except Exception as exc:
            return AttemptResult(
                sandbox_id=getattr(agent, "sandbox_id", request.sandbox_id),
                error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
            )
        finally:
            if agent is not None:
                with_close = getattr(agent, "close", None)
                if with_close is not None:
                    try:
                        await agent.close()
                    except Exception as exc:
                        # Preserve the result (including the sandbox id) or cancellation
                        # so the driver can finish the attempt's lifecycle.
                        logger.warning("[agent-worker] agent close failed: %s", exc, exc_info=True)


class AgentWorkerPool:
    """Driver-side handle to a fixed set of :class:`AgentWorker` actors."""

    def __init__(
        self,
        ds_configs: dict[int, Any],
        num_workers: int,
        max_concurrency: int,
    ) -> None:
        self._ds_configs = ds_configs
        self._num_workers = int(num_workers)
        self._max_concurrency = int(max_concurrency)
        self._worker_cls = ray.remote(AgentWorker).options(
            runtime_env={"env_vars": forwarded_env_vars()}
        )
        self._workers = [self._new_worker() for _ in range(self._num_workers)]
        self._inflight = [0] * self._num_workers
        logger.info(
            "[init] agent worker pool: workers=%d max_concurrency=%d",
            self._num_workers, self._max_concurrency,
        )

    def _new_worker(self):
        """Create one worker actor that labels its sandboxes with the driver's run id."""
        return self._worker_cls.remote(self._ds_configs, self._max_concurrency, RUN_ID)

    def _claim_worker(self) -> tuple[int, Any]:
        """Return the worker with the fewest attempts in flight.

        Round-robin keeps sending work to a worker that is already running a
        straggler while its peers sit idle. Ties go to the lowest index, so an idle
        pool still spreads attempts evenly.
        """
        index = min(range(self._num_workers), key=self._inflight.__getitem__)
        self._inflight[index] += 1
        return index, self._workers[index]

    async def run_attempt(self, request: AttemptRequest) -> AttemptResult:
        """Run one attempt on a worker.

        A dead worker is replaced and the attempt reported as failed, so the driver's
        existing per-trajectory retry handles it. On cancellation the remote task is
        cancelled and, when the worker created the sandbox itself, briefly waited on so
        its cleanup can delete that sandbox before the driver moves on.
        """
        index, worker = self._claim_worker()
        try:
            ref = worker.run_attempt.remote(request)
            try:
                return await ref
            except asyncio.CancelledError:
                ray.cancel(ref)
                if request.sandbox_id is None:
                    # A worker-owned sandbox is unknown to the driver, so give the
                    # worker a bounded chance to delete it before moving on.
                    try:
                        await asyncio.wait_for(
                            asyncio.shield(ref), timeout=_CANCEL_TIMEOUT_SECONDS
                        )
                    except asyncio.TimeoutError:
                        logger.warning(
                            "[agent-worker] worker %d still busy after cancel; its "
                            "sandbox may leak until the exit-time sweep", index,
                        )
                    except (asyncio.CancelledError, ray.exceptions.RayError):
                        pass
                    except Exception as exc:
                        logger.warning("[agent-worker] cleanup after cancel failed: %s", exc)
                raise
            except ray.exceptions.RayActorError as exc:
                # Every attempt in flight on that actor lands here. Replace it once:
                # without this guard the others each build a replacement that is
                # dropped right away, paying the actor startup cost for nothing.
                if self._workers[index] is worker:
                    logger.error("[agent-worker] worker %d died, replacing it: %s", index, exc)
                    self._workers[index] = self._new_worker()
                return AttemptResult(sandbox_id=request.sandbox_id, error=f"agent worker died: {exc}")
        finally:
            self._inflight[index] -= 1

    def shutdown(self) -> None:
        """Kill all worker actors."""
        for worker in self._workers:
            try:
                ray.kill(worker)
            except Exception as exc:
                logger.warning("[agent-worker] kill failed: %s", exc)
        self._workers = []

