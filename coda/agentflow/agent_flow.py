#!/usr/bin/env python3
"""AgentFlow: orchestrator for RL agent trajectories."""
import asyncio
import contextlib
import copy
import functools
import json
import logging
import os
import socket
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any

import httpx
from fastapi import status

from coda.agentflow.agent.base_agent import BaseAgent
from coda.reward.reward import Reward
from coda.agentflow.trajectory_store import (
    FloatSeq,
    IntSeq,
    Trajectory,
    TrajectoryStore,
    TrajectoryStatus,
)
from coda.agentflow.trajectory_queue import GROUP_RM_SCORED_KEY, TrajQueue
from coda.agentflow.tokenizer_manager import (
    BaseTokenizerManager,
    create_tokenizer_manager,
)
from coda.agentflow.agent_worker import (
    AgentWorkerPool,
    AttemptRequest,
    build_data_source_context,
)
from coda.agentflow.sandbox import SandboxClient
from coda.agentflow.sandbox.base import RUN_LABEL, close_and_delete_all
from coda.agentflow.utils import CONTEXT_LENGTH_EXCEEDED, setup_sandbox

logger = logging.getLogger(__name__)

_ROLLOUT_SINGLE_TURN = "single_turn"
_ROLLOUT_MULTI_TURN = "multi_turn"
# Min gap between a client's keep-alive and its server's: a client stalled longer than this
# would reuse a connection the server already closed.
_MIN_KEEPALIVE_MARGIN_SECONDS = 10


def check_keepalive_config(config) -> None:
    """Fail fast unless each client keep-alive is well below its server's keep-alive."""
    for client_key, server_key in (
        ("agentflow.router.agent_client_keepalive_seconds", "agentflow.router.agent_server_keepalive_seconds"),
        ("agentflow.router.rollout_client_keepalive_seconds", "rollout.env_vars.SGLANG_TIMEOUT_KEEP_ALIVE"),
    ):
        client, server = (float(functools.reduce(getattr, key.split("."), config)) for key in (client_key, server_key))
        if server - client < _MIN_KEEPALIVE_MARGIN_SECONDS:
            raise ValueError(
                f"{client_key}={client:g} must be at least {_MIN_KEEPALIVE_MARGIN_SECONDS}s below "
                f"{server_key}={server:g}, so the client closes idle connections before the server does"
            )


def get_rollout_mode(ds_unit) -> str:
    """Determine rollout mode from a data source unit config.

    Returns 'multi_turn' if agent.name is set, otherwise 'single_turn'.
    """
    agent_name = ds_unit.get("agent", {}).get("name")
    if agent_name:
        return _ROLLOUT_MULTI_TURN
    return _ROLLOUT_SINGLE_TURN


def _active_chat(traj: Trajectory) -> list[dict[str, Any]] | Any:
    """Return the chat-completions segment at active_segment_id, for resume/reward use.

    Falls back to traj.prompt when there is no stored chat yet (fresh trajectory).
    """
    active_id = traj.active_segment_id
    if active_id in traj.chat_completions:
        return traj.chat_completions[active_id]
    return traj.prompt


class AgentFlow:
    """Orchestrator: Router in background thread, TrajectoryStore shared with Router, one Agent per trajectory.

    Supports multiple data sources, each with its own agent/reward/token config.

    Usage: af = AgentFlow(config); rewards = await af.generate(trajectories)
    """

    # -------------------------------------------------------------------------
    # Initialization
    # -------------------------------------------------------------------------

    def __init__(self, config: Any):
        self.config = config
        group_sizes: dict[int, int] = {}
        group_rm_ds: set[int] = set()
        for ds_index, ds_cfg in enumerate(self.config.data_sources):
            group_sizes[ds_index] = int(ds_cfg.num_trajectories_per_prompt)
            if ds_cfg.reward.group_rm:
                group_rm_ds.add(ds_index)
        self.traj_queue = TrajQueue(group_sizes=group_sizes, group_rm_ds=group_rm_ds)
        self.retry_limit = self.config.rollout.retry_limit
        self.accumulate_reasoning = self.config.agentflow.router.accumulate_reasoning
        self.r3_enabled = self.config.trainer.use_rollout_routing_replay
        router_cfg = self.config.agentflow.router
        self.r3_decode_workers = int(router_cfg.get("r3_decode_workers", 0))
        self.max_response_len_per_trajectory = int(self.config.data_sources[0].max_response_len_per_trajectory)
        self.partial_rollout_enabled = self.config.rollout.partial
        self.mask_offpolicy_in_partial_rollout = self.config.rollout.mask_offpolicy_in_partial_rollout
        self.trajectory_store = TrajectoryStore()
        # ds_sandbox_clients: one shared sandbox client per data source.
        # _sandbox_ids / _sandbox_contexts: per-trajectory sandbox id and its
        # prepare_sandbox result, kept so partial resume reuses the same sandbox.
        self.ds_sandbox_clients: dict[int, SandboxClient | None] = {}
        self._sandbox_ids: dict[str, str] = {}
        self._sandbox_contexts: dict[str, dict[str, Any]] = {}
        self._sandbox_ds_indices: dict[str, int] = {}
        # Set once the exit-time sweep has run, so the signal handler and main()'s
        # finally do not repeat it.
        self._sandboxes_deleted = False
        # Optional per-data-source cap (sandbox.max_concurrency) on sandboxes in use,
        # i.e. on concurrent multi-turn attempts of that source.
        self._ds_sandbox_sems: dict[int, asyncio.Semaphore] = {}
        self.router = None
        self.tokenizer_manager: BaseTokenizerManager | None = None
        self._active_tasks: set[asyncio.Task] = set()
        self._inflight_queue_write_futures: set[asyncio.Future] = set()
        self._resources = contextlib.AsyncExitStack()

        self._max_connections = int(self.config.agentflow.router.max_connections)
        check_keepalive_config(self.config)
        self._agent_client_keepalive_seconds = float(self.config.agentflow.router.agent_client_keepalive_seconds)
        # Per-request generation + shared bounded control client, both gated by a
        # semaphore -> each pool's C~=1 so httpcore's O(C^2) _assign stays cheap.
        self._generate_sem = asyncio.Semaphore(self._max_connections)
        self._control_sem = asyncio.Semaphore(self._max_connections)
        self._control_client: httpx.AsyncClient | None = None
        self._generate_client: httpx.AsyncClient | None = None

        # Per-data-source agent classes and reward functions (keyed by ds index)
        self.ds_agent_classes: dict[int, type[BaseAgent] | None] = {}
        self.ds_reward_fns: dict[int, Any] = {}
        self.ds_configs: dict[int, Any] = {}  # per-data-source unit configs

        self._init_per_datasource()

        logger.info("[init] retry_limit=%s data_sources=%d", self.retry_limit, len(self.ds_configs))
        self._run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._init_tokenizer()
        self._init_router()
        self._init_agent_worker_pool()
        logger.info("[init] AgentFlow ready")

    def _init_agent_worker_pool(self) -> None:
        """Create the out-of-process agent pool when agentflow.agent_workers > 0."""
        num_workers = int(self.config.agentflow.agent_workers)
        self.agent_worker_pool: AgentWorkerPool | None = None
        if num_workers <= 0:
            return
        # Single-turn rollout never enters an agent loop, so the pool would sit idle.
        if all(
            get_rollout_mode(ds_cfg) == _ROLLOUT_SINGLE_TURN
            for ds_cfg in self.ds_configs.values()
        ):
            logger.info("[init] agent worker pool skipped: all data sources are single-turn")
            return
        # A sandbox the agent creates itself is only known to the worker, so a cancelled
        # attempt cannot hand its id back for partial resume. Sources whose reward owns
        # sandbox setup (prepare_sandbox) are created by the driver and unaffected.
        if self.partial_rollout_enabled:
            for ds_index, ds_cfg in self.ds_configs.items():
                if get_rollout_mode(ds_cfg) == _ROLLOUT_SINGLE_TURN:
                    continue
                if self.ds_sandbox_clients.get(ds_index) is None:
                    continue
                if getattr(self.ds_reward_fns.get(ds_index), "prepare_sandbox", None) is None:
                    raise ValueError(
                        f"agentflow.agent_workers>0 with rollout.partial requires "
                        f"data_sources[{ds_index}].reward to provide prepare_sandbox, so the "
                        "driver owns the sandbox and can reuse it after an abort"
                    )
        self.agent_worker_pool = AgentWorkerPool(
            ds_configs=self.ds_configs,
            num_workers=num_workers,
            max_concurrency=int(self.config.agentflow.agent_worker_max_concurrency),
        )

    def _init_tokenizer(self) -> None:
        """Initialize tokenizer from config."""
        tokenizer_cfg = self.config.agentflow.tokenizer
        self.tokenizer_manager = create_tokenizer_manager(
            tokenizer_cfg, self.config.hf_model_path, getattr(self.config, "multimodal", None)
        )
        self._resources.callback(self.tokenizer_manager.shutdown)
        logger.info(
            "[init] tokenizer=%s manager=%s workers=%d",
            self.tokenizer_manager.tokenizer.__class__.__name__,
            self.tokenizer_manager.mode,
            self.tokenizer_manager.num_workers,
        )

    @staticmethod
    def _resolve_local_ip() -> str:
        """Resolve the local machine's routable IP address."""
        try:
            # Connect to an external address to determine which local interface is used.
            # No data is actually sent; this just lets the OS pick the right source IP.
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect(("8.8.8.8", 80))
                return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"

    @staticmethod
    def _find_free_port() -> int:
        """Find and return a free TCP port on the local machine."""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("", 0))
            return s.getsockname()[1]

    def _init_router(self) -> None:
        """Initialize and start Router in a background thread."""
        from coda.agentflow.router.router import Router

        router_config = self.config.agentflow.router
        router_ip = router_config.ip
        router_port = router_config.port
        # Auto-resolve local IP when not explicitly configured, so that rollout
        # workers on other nodes can reach this router without manual setup.
        if not router_ip:
            router_ip = self._resolve_local_ip()
            router_config.ip = router_ip
            logger.info("[init] auto-resolved router IP to %s", router_ip)
        # Auto-assign a free port when configured as 0.
        if not router_port:
            router_port = self._find_free_port()
            router_config.port = router_port
            logger.info("[init] auto-assigned router port to %d", router_port)
        self.router_url = f"http://{router_ip}:{router_port}"

        self._control_client = httpx.AsyncClient(
            timeout=router_config.proxy_timeout_seconds,
            limits=httpx.Limits(max_connections=self._max_connections),
        )

        # Shared client for generate calls: creating one per trajectory loads the CA bundle synchronously and blocks
        # the event loop. Connections are not reused (generate calls last seconds to minutes): a reused idle
        # connection can be closed by uvicorn's 5s keep-alive while this loop is stalled, which surfaces as
        # httpx.ReadError.
        self._generate_client = httpx.AsyncClient(
            timeout=float(router_config.proxy_timeout_seconds),
            limits=httpx.Limits(
                max_connections=self._max_connections,
                max_keepalive_connections=0,
            ),
        )

        async def _shutdown_router() -> None:
            await self._generate_client.aclose()
            await self._control_client.aclose()
            await self.router.shutdown()
            self.router = None

        self._resources.push_async_callback(_shutdown_router)
        logger.info("[init] router at %s", self.router_url)

        self.router = Router(
            config=router_config,
            middleware_kwargs={k: v for k, v in vars(self).items() if not k.startswith("_")},
        )
        self.router.start_background(host="0.0.0.0", port=router_port)
        logger.info("[init] router ready at %s", self.router_url)

    def _init_per_datasource(self) -> None:
        """Initialize agent classes, reward functions and sandbox clients per data source."""

        for idx, ds_cfg in enumerate(self.config.data_sources):
            self.ds_configs[idx] = ds_cfg
            context = build_data_source_context(ds_cfg)
            sandbox_client = context.sandbox_client
            self.ds_sandbox_clients[idx] = sandbox_client
            self.ds_agent_classes[idx] = context.agent_class
            self.ds_reward_fns[idx] = context.reward_fn

            max_concurrency = int(ds_cfg.sandbox.max_concurrency)
            if sandbox_client is not None and max_concurrency > 0:
                self._ds_sandbox_sems[idx] = asyncio.Semaphore(max_concurrency)
                logger.info("[init] ds[%d] sandbox max_concurrency=%d", idx, max_concurrency)
            if sandbox_client is not None:
                logger.info("[init] ds[%d] sandboxes are labelled %s", idx, RUN_LABEL)
            if context.agent_class is not None:
                logger.info("[init] ds[%d] agent=%s", idx, context.agent_cfg["name"])
            if context.reward_fn:
                logger.info("[init] ds[%d] reward_fn=%s", idx, context.reward_fn.__class__.__name__)
            else:
                logger.info("[init] ds[%d] no reward_fn configured", idx)

    # -------------------------------------------------------------------------
    # Public interface
    # -------------------------------------------------------------------------

    async def generate(self, trajectories: list[Trajectory]) -> list[Reward]:
        """Run trajectories concurrently and return rewards in the same order."""
        # Expand the default asyncio thread pool so that concurrent pod-creation
        # (asyncio.to_thread) calls don't starve agent.run() inference threads.
        if not hasattr(self, '_executor_expanded'):
            asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=8192))
            self._executor_expanded = True
            logger.info("Expanded default thread pool executor to max_workers=%d", 8192)
        logger.info("[generate] trajectories=%d", len(trajectories))
        tasks: list[asyncio.Task] = []
        for trajectory in trajectories:
            ds_index = trajectory.ds_index
            if ds_index not in self.ds_configs:
                raise ValueError(
                    f"[{trajectory.trajectory_id}] invalid ds_index={ds_index} "
                    f"(is_eval={trajectory.is_eval})"
                )
            if trajectory.status in (TrajectoryStatus.COMPLETED, TrajectoryStatus.FAILED):
                tasks.append(asyncio.create_task(self._reemit_existing(trajectory)))
                continue
            if trajectory.status == TrajectoryStatus.GENERATING:
                raise ValueError(
                    f"[{trajectory.trajectory_id}] unsupported input status for generate(): "
                    f"{trajectory.status}"
                )
            # Pre-register so abort() can mark this trajectory even before
            # _run_trajectory reaches its own store.add().
            if not self.trajectory_store.trajectory_data.get(trajectory.trajectory_id):
                self.trajectory_store.add(trajectory.trajectory_id, trajectory)
            tasks.append(asyncio.create_task(self._run_trajectory(trajectory)))
        for task in tasks:
            self._active_tasks.add(task)
            task.add_done_callback(self._active_tasks.discard)
        results = await asyncio.gather(*tasks, return_exceptions=True)
        rewards: list[Reward] = []
        for index, reward in enumerate(results):
            if isinstance(reward, BaseException):
                logger.warning("[generate] trajectory %d failed unexpectedly: %s", index, reward)
                rewards.append(Reward(final_reward=0.0, is_valid=False))
            else:
                rewards.append(reward)
        positive = sum(1 for r in rewards if r.final_reward and r.final_reward > 0)
        logger.info(
            "[generate] done rewards=%s positive(>0)=%d/%d (%.2f%%)",
            [r.final_reward for r in rewards],
            positive, len(rewards),
            positive / len(rewards) * 100 if rewards else 0.0,
        )
        return rewards

    async def abort(self) -> None:
        """Abort active rollouts and wait until no stale trajectory writes remain.

        Abort every active trajectory.
        """

        # 1. Abort LLM worker requests via Router.
        try:
            async with self._control_sem:
                resp = await self._control_client.post(f"{self.router_url}/abort_all_workers")
            resp.raise_for_status()
            logger.info("[abort] abort_all_workers: %s", resp.json())
        except Exception as exc:
            logger.warning("[abort] abort_all_workers failed: %s", exc)
            raise

        # 2. Cancel active asyncio tasks.
        tasks = list(self._active_tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        # 3. Wait for pending trajectory queue writes.
        if self._inflight_queue_write_futures:
            await asyncio.gather(*list(self._inflight_queue_write_futures), return_exceptions=True)

        # 4. Wait for Router middleware writes to finish.
        await self._wait_inflight_requests_complete()

        # 5. Mark remaining active trajectories as ABORTED. Keep ids, not objects, so each
        # emit can free its original as soon as the snapshot is taken.
        aborted_ids: list[str] = []
        for tid in list(self.trajectory_store.trajectory_data.keys()):
            attempts = self.trajectory_store.trajectory_data.get(tid)
            if not attempts:
                continue
            latest = attempts[-1]
            if latest.status in (TrajectoryStatus.COMPLETED, TrajectoryStatus.ABORTED):
                continue
            logger.info("[abort] Marking trajectory=%s attempt=%d as ABORTED", tid, latest.attempt_id)
            latest.status = TrajectoryStatus.ABORTED
            self.trajectory_store.update(tid, latest)
            aborted_ids.append(tid)
        latest = attempts = None
        if aborted_ids:
            await asyncio.gather(*[self._emit_aborted(tid) for tid in aborted_ids])
        logger.info("[abort] complete aborted=%d", len(aborted_ids))

    async def _emit_aborted(self, trajectory_id: str) -> None:
        if attempts := self.trajectory_store.trajectory_data.get(trajectory_id):
            await self._emit_terminal_trajectory(attempts[-1])

    async def _wait_inflight_requests_complete(self) -> None:
        """Wait for Router middleware handlers after rollout tasks are cancelled."""
        try:
            async with self._control_sem:
                resp = await self._control_client.post(
                    f"{self.router_url}/wait_inflight_requests_complete",
                )
            resp.raise_for_status()
            logger.info("[abort] inflight requests complete: %s", resp.json())
        except Exception as exc:
            logger.warning("[abort] wait inflight requests complete failed: %s", exc)
            raise

    async def clear(self) -> None:
        """Release all resources: trajectory store, router, tokenizer."""
        logger.info("[clear] clearing AgentFlow")
        # Release before clearing the store: _release_sandbox resolves the backend
        # client through the trajectory's data source.
        for trajectory_id in list(self._sandbox_ids):
            await self._release_sandbox(trajectory_id)
        self.trajectory_store.clear()
        await self._resources.aclose()

    def delete_all_sandboxes(self, timeout_seconds: float) -> None:
        """Stop creating sandboxes and delete every one this run created.

        Every process labels its sandboxes with the driver's run id, so one
        label-scoped sweep covers the driver and every agent worker -- including a
        worker that died earlier. Workers are killed first: once they are gone,
        nothing can create a sandbox after the sweep. Synchronous: it runs once, on
        the way out of the process.
        """
        if self._sandboxes_deleted:
            logger.info("Sandboxes already deleted; skipping the second sweep.")
            return
        self._sandboxes_deleted = True
        if self.agent_worker_pool is not None:
            self.agent_worker_pool.shutdown()
        clients = [client for client in self.ds_sandbox_clients.values() if client is not None]
        if not clients:
            logger.info("No sandboxes to delete.")
            return
        close_and_delete_all(clients, timeout_seconds)

    # -------------------------------------------------------------------------
    # Trajectory execution
    # -------------------------------------------------------------------------

    async def _run_trajectory(self, traj: Trajectory) -> Reward:
        """Run one trajectory with retry, dispatching to single- or multi-turn mode."""
        ds_index = traj.ds_index
        rollout_mode = get_rollout_mode(self.ds_configs[ds_index])
        attempt_traj_template = self._prepare_attempt_template(traj)
        base_attempt_id = traj.attempt_id
        for local_retry_idx in range(self.retry_limit):
            attempt_id = base_attempt_id + local_retry_idx
            attempt_traj = attempt_traj_template.model_copy(deep=True)
            attempt_traj.attempt_id = attempt_id
            attempt_traj.status = TrajectoryStatus.GENERATING
            if local_retry_idx == 0:
                self.trajectory_store.update(traj.trajectory_id, attempt_traj)
            else:
                self.trajectory_store.add(traj.trajectory_id, attempt_traj)

            try:
                if rollout_mode == _ROLLOUT_SINGLE_TURN:
                    reward = await self._execute_single_turn(traj, attempt_id)
                else:
                    reward = await self._execute_multi_turn(traj, attempt_id)
            except Exception as exc:
                # CancelledError (BaseException) is intentionally not caught — abort() step 4 handles it.
                logger.warning(
                    "[%s] Attempt %d/%d failed: %s\n%s",
                    traj.trajectory_id, local_retry_idx + 1, self.retry_limit, exc, traceback.format_exc(),
                )
                attempt_traj.status = TrajectoryStatus.FAILED
                self.trajectory_store.update(traj.trajectory_id, attempt_traj)
                await self._router_session_request(
                    "POST",
                    "/abort_session",
                    traj.trajectory_id,
                    attempt_id,
                )
                if local_retry_idx == self.retry_limit - 1:
                    logger.error("[%s] All %d attempts failed", traj.trajectory_id, self.retry_limit)
                    if dump_path := self.config.agentflow.dump_trajectory_path:
                        self._dump_trajectory(attempt_traj, dump_path)
                    await self._emit_terminal_trajectory(attempt_traj)
                    return Reward(final_reward=0.0, is_valid=False)
            # else: _execute_*_turn returned successfully without raising exception — process the reward.
            else:
                terminal_traj = self._post_process_reward(traj.trajectory_id, attempt_id, reward)
                if terminal_traj:
                    await self._emit_terminal_trajectory(terminal_traj)
                else:
                    logger.info(
                        "[%s] attempt %d: trajectory already emitted by abort(), skipping",
                        traj.trajectory_id, attempt_id,
                    )
                await self._router_session_request(
                    "DELETE",
                    "/release_session",
                    traj.trajectory_id,
                    attempt_id,
                )
                logger.info("[%s] Attempt %d complete, reward=%s", traj.trajectory_id, attempt_id, reward.final_reward)
                return reward

    def _prepare_attempt_template(self, traj: Trajectory) -> Trajectory:
        """Prepare the mutable template used for all attempts of one submitted trajectory."""
        attempt_traj_template = traj.model_copy(deep=True)
        existing_response_len = len(attempt_traj_template.rollout_log_probs)
        if (
            self.partial_rollout_enabled
            and self.mask_offpolicy_in_partial_rollout
            and existing_response_len > 0
        ):
            if len(attempt_traj_template.loss_masks) != existing_response_len:
                raise ValueError(
                    f"[{traj.trajectory_id}] loss_masks length {len(attempt_traj_template.loss_masks)} "
                    f"!= rollout_log_probs length {existing_response_len}"
                )
            if len(attempt_traj_template.rollout_weight_versions) != existing_response_len:
                raise ValueError(
                    f"[{traj.trajectory_id}] rollout_weight_versions length "
                    f"{len(attempt_traj_template.rollout_weight_versions)} "
                    f"!= rollout_log_probs length {existing_response_len}"
                )
            masked_tokens = sum(1 for mask in attempt_traj_template.loss_masks if mask)
            zero_tokens = existing_response_len - masked_tokens
            attempt_traj_template.loss_masks = IntSeq([0] * existing_response_len)
            logger.info(
                "[partial_resume] partial rollout resume: [%s] masked %d existing loss tokens "
                "(response_len=%d pre_zero=%d rollout_weight_versions_len=%d)",
                traj.trajectory_id,
                masked_tokens,
                existing_response_len,
                zero_tokens,
                len(attempt_traj_template.rollout_weight_versions),
            )
        return attempt_traj_template

    async def _execute_multi_turn(self, traj: Trajectory, attempt_id: int) -> Reward:
        """Execute one multi-turn attempt, bounded by the source's sandbox.max_concurrency.

        The slot covers the attempt's whole sandbox lifetime (setup_sandbox or the
        agent's own create -> run -> release), so it caps sandboxes in use. An
        asyncio semaphore is released on cancellation, so abort() cannot leak slots.
        """
        sandbox_sem = self._ds_sandbox_sems.get(traj.ds_index)
        async with sandbox_sem or contextlib.nullcontext():
            return await self._run_multi_turn_attempt(traj, attempt_id)

    async def _run_multi_turn_attempt(self, traj: Trajectory, attempt_id: int) -> Reward:
        """Execute one multi-turn attempt via an Agent instance."""
        ds_index = traj.ds_index
        ds_cfg = self.ds_configs[ds_index]
        agent_class = self.ds_agent_classes[ds_index]
        reward_fn = self.ds_reward_fns[ds_index]
        agent_cfg = ds_cfg.agent if hasattr(ds_cfg, 'agent') else ds_cfg.get("agent", {})

        max_response_len_per_trajectory = int(ds_cfg.max_response_len_per_trajectory)

        sandbox_client = self.ds_sandbox_clients.get(ds_index)
        # Reuse the sandbox and its prepare_sandbox result on partial resume;
        # re-preparing would snapshot the already-modified workspace.
        sandbox_id = self._sandbox_ids.get(traj.trajectory_id)
        sandbox_context = self._sandbox_contexts.get(traj.trajectory_id, {})
        resume = sandbox_id is not None
        agent = None
        result_sandbox_id = sandbox_id
        keep_sandbox = False
        try:
            prepare_sandbox = getattr(reward_fn, "prepare_sandbox", None)
            if prepare_sandbox is not None and sandbox_id is None:
                sandbox_id, sandbox_context = await setup_sandbox(
                    sandbox_client, traj.metadata, prepare_sandbox)
                result_sandbox_id = sandbox_id

            payload = {
                "prompt": copy.deepcopy(_active_chat(traj)),
                "initial_prompt": copy.deepcopy(traj.prompt),
                "label": copy.deepcopy(traj.label),
                "metadata": {**copy.deepcopy(traj.metadata), **sandbox_context},
                "resume": resume,
            }
            # Agent constructor kwargs decided per attempt. Both the in-process path and
            # the worker path build the agent from this one dict.
            agent_kwargs = {
                "router_url": f"{self.router_url}/{traj.trajectory_id}/{attempt_id}",
                "max_response_len_per_trajectory": max_response_len_per_trajectory,
                "http_keepalive_seconds": self._agent_client_keepalive_seconds,
            }
            if self.agent_worker_pool is None:
                agent = agent_class(
                    **agent_kwargs,
                    **agent_cfg,
                    reward_fn=reward_fn,
                    sandbox_client=sandbox_client,
                    sandbox_id=sandbox_id,
                )
                reward = await agent.run_trajectory(payload)
            else:
                result = await self.agent_worker_pool.run_attempt(AttemptRequest(
                    ds_index=ds_index,
                    trajectory_id=traj.trajectory_id,
                    attempt_id=attempt_id,
                    payload=payload,
                    agent_kwargs=agent_kwargs,
                    sandbox_id=sandbox_id,
                ))
                result_sandbox_id = result.sandbox_id or sandbox_id
                if result.error:
                    raise RuntimeError(result.error)
                reward = result.reward

            attempts = self.trajectory_store.get(
                [traj.trajectory_id], attempt_id=attempt_id).get(traj.trajectory_id) or []
            completed_attempt = attempts[-1] if attempts else None
            if completed_attempt is None:
                raise RuntimeError(
                    f"[{traj.trajectory_id}] attempt {attempt_id} missing from trajectory store "
                    "after agent completed"
                )

            if not completed_attempt.rollout_log_probs:
                raise RuntimeError(f"[{traj.trajectory_id}] attempt {attempt_id} completed without rollout log probs")

            if not any(segment.trainable for segment in completed_attempt.segments):
                raise RuntimeError(f"[{traj.trajectory_id}] attempt {attempt_id} completed without trainable Segment")

            return reward
        except asyncio.CancelledError:
            keep_sandbox = self.partial_rollout_enabled
            raise
        finally:
            try:
                if agent is not None:
                    await agent.close()
            except Exception as exc:
                logger.warning("[%s] agent close failed: %s", traj.trajectory_id, exc, exc_info=True)
            finally:
                if agent is not None:
                    result_sandbox_id = agent.sandbox_id
                if result_sandbox_id is not None:
                    self._sandbox_ids[traj.trajectory_id] = result_sandbox_id
                    self._sandbox_contexts[traj.trajectory_id] = sandbox_context
                    self._sandbox_ds_indices[traj.trajectory_id] = ds_index
                if not keep_sandbox:
                    await self._release_sandbox(traj.trajectory_id)

    async def _release_sandbox(self, trajectory_id: str) -> None:
        """Delete a sandbox retained for partial resume."""
        self._sandbox_contexts.pop(trajectory_id, None)
        sandbox_id = self._sandbox_ids.pop(trajectory_id, None)
        ds_index = self._sandbox_ds_indices.pop(trajectory_id, None)
        if sandbox_id is None:
            return
        try:
            # A trajectory's data source owns the client that created its sandbox.
            if ds_index is None:
                ds_index = self.trajectory_store.trajectory_data[trajectory_id][-1].ds_index
            await asyncio.to_thread(self.ds_sandbox_clients[ds_index].delete, sandbox_id)
        except Exception as exc:
            logger.warning("[%s] Failed to delete sandbox %s: %s", trajectory_id, sandbox_id, exc)

    async def _execute_single_turn(self, traj: Trajectory, attempt_id: int) -> Reward:
        """Execute one single-turn attempt directly through the Router (no agent)."""
        ds_index = traj.ds_index
        ds_cfg = self.ds_configs[ds_index]
        reward_fn = self.ds_reward_fns[ds_index]

        async with self._generate_sem:
            messages = copy.deepcopy(_active_chat(traj))  # already normalized to list[dict] by _build_messages
            response = await self._generate_client.post(
                f"{self.router_url}/{traj.trajectory_id}/{attempt_id}/v1/chat/completions",
                json={
                    "model": "default",
                    "messages": messages,
                    "max_tokens": int(ds_cfg.max_response_len_per_trajectory),
                },
            )
        is_context_length_exceeded = False
        if response.status_code == httpx.codes.BAD_REQUEST:
            try:
                err = response.json().get("error", {})
            except Exception:
                err = {}
            is_context_length_exceeded = err.get("type") == CONTEXT_LENGTH_EXCEEDED
        if is_context_length_exceeded:
            logger.info("[%s] max_response_len_per_trajectory exhausted, using partial response", traj.trajectory_id)
        else:
            response.raise_for_status()

        trajs = self.trajectory_store.get([traj.trajectory_id], attempt_id=attempt_id).get(traj.trajectory_id) or []
        traj_out = trajs[-1] if trajs else None
        if not traj_out:
            logger.warning("[%s] Trajectory not found in store after single-turn", traj.trajectory_id)
        if reward_fn:
            reward_messages = copy.deepcopy(_active_chat(traj_out) if traj_out else messages)
            # Off the event loop: a reward_fn can be CPU-heavy (e.g. sympy), and running it
            # inline would stall every other concurrent rollout. Multi-turn agents already
            # wrap their reward_fn in asyncio.to_thread for the same reason.
            return await asyncio.to_thread(
                reward_fn,
                reward_messages, traj.label,
                traj_out.model_dump() if traj_out else {},
                max_tokens=int(ds_cfg.max_response_len_per_trajectory),
            )
        logger.warning("[%s] No reward_fn configured, defaulting to 0.0", traj.trajectory_id)
        return Reward(final_reward=0.0, is_valid=False)

    def _post_process_reward(self, trajectory_id: str, attempt_id: int, reward: Reward) -> Trajectory | None:
        """Finalize reward-related trajectory state and persist it."""
        trajs = self.trajectory_store.get([trajectory_id], attempt_id=attempt_id)
        if not trajs.get(trajectory_id):
            logger.warning("[%s] Trajectory not found in store", trajectory_id)
            return None
        traj = trajs[trajectory_id][-1]
        traj.reward = reward.final_reward
        # An unjudged reward falls back to the sign of the reward; explicit verdicts win.
        traj.is_correct = (
            reward.is_correct if reward.is_correct is not None else reward.final_reward > 0
        )
        traj.status = TrajectoryStatus.COMPLETED
        if not reward.is_valid:
            traj.masked_out = True
        if reward.extra_info:
            traj.metadata.update(reward.extra_info)
        if reward.completion_rewards:
            all_triplets = [trip for seg in traj.segments for trip in seg.triplets]
            if len(reward.completion_rewards) != len(all_triplets):
                raise ValueError(
                    f"[{trajectory_id}] completion_rewards length ({len(reward.completion_rewards)}) "
                    f"does not match triplet count ({len(all_triplets)})"
                )
            for triplet, completion_reward in zip(all_triplets, reward.completion_rewards):
                triplet.reward = completion_reward
        n = len(traj.rollout_log_probs)
        if n > 0:
            token_rewards = [0.0] * n
            token_rewards[-1] = reward.final_reward
            traj.token_rewards = FloatSeq(token_rewards)
        self.trajectory_store.update(trajectory_id, traj)
        logger.debug("[%s] Stored reward=%s", trajectory_id, reward.final_reward)
        if dump_path := self.config.agentflow.dump_trajectory_path:
            self._dump_trajectory(traj, dump_path)
        return traj

    def _dump_trajectory(self, traj: Trajectory, base_dir: str) -> None:
        """Save trajectory as JSON to <base_dir>/<run_timestamp>/ for offline analysis."""
        try:
            dump_dir = os.path.join(base_dir, self._run_timestamp)
            os.makedirs(dump_dir, exist_ok=True)
            data = traj.model_dump()
            fname = f"{traj.trajectory_id}_a{traj.attempt_id}.json"
            path = os.path.join(dump_dir, fname)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2, default=str)
            logger.info("[%s] Trajectory dumped to %s", traj.trajectory_id, path)
        except Exception as exc:
            logger.warning("[%s] Failed to dump trajectory: %s", traj.trajectory_id, exc)

    def _dump_group_rm(
        self,
        prompt_id: str,
        trajs: list[Trajectory],
        base_dir: str,
        rewards: list[Reward] | None = None,
        error: str | None = None,
    ) -> None:
        """Append one group_rm result line to <base_dir>/<run_timestamp>/group_rm.jsonl.

        The per-trajectory JSON from _post_process_reward still holds the __call__
        reward; this line records the group_rm result that overrode it.
        """
        try:
            dump_dir = os.path.join(base_dir, self._run_timestamp)
            os.makedirs(dump_dir, exist_ok=True)
            entries = []
            for i, traj in enumerate(trajs):
                entry = {"trajectory_id": traj.trajectory_id, "attempt_id": traj.attempt_id}
                if rewards is not None:
                    entry.update(reward=rewards[i].final_reward, is_correct=traj.is_correct,
                                 is_valid=rewards[i].is_valid, extra_info=rewards[i].extra_info)
                entries.append(entry)
            record = {
                "prompt_id": prompt_id,
                "status": "failed" if error else "ok",
                "error": error,
                "trajectories": entries,
            }
            with open(os.path.join(dump_dir, "group_rm.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        except Exception as exc:
            logger.warning("[%s] Failed to dump group_rm result: %s", prompt_id, exc)

    @staticmethod
    def _copy_for_queue(trajectory: Trajectory) -> Trajectory:
        """Deep-copy a terminal trajectory, sharing its multimodal tensors by reference.

        The store drops the original right after the queue write, so the (large) per-image tensors
        need not be duplicated. Runs synchronously on the event loop, so nothing observes the
        temporarily detached field.
        """
        inputs = trajectory.multimodal_train_inputs
        if not inputs:
            return trajectory.model_copy(deep=True)
        trajectory.multimodal_train_inputs = None
        try:
            copy = trajectory.model_copy(deep=True)
        finally:
            trajectory.multimodal_train_inputs = inputs
        copy.multimodal_train_inputs = inputs
        return copy

    async def _emit_terminal_trajectory(self, trajectory: Trajectory) -> None:
        """Push a terminal trajectory to the queue and remove it from the store.
        Eval trajectories share this queue; RolloutSampler splits them out by is_eval.
        """
        # R3 rows are a view of a growable buffer: clone them rather than deep-copy the
        # spare capacity along with the rest of the trajectory.
        routed_experts = trajectory.rollout_routed_experts
        trajectory.rollout_routed_experts = None
        trajectory_id = trajectory.trajectory_id
        prompt_id, ds_index = trajectory.prompt_id, trajectory.ds_index
        try:
            snapshot = self._copy_for_queue(trajectory)
            if routed_experts is not None:
                snapshot.rollout_routed_experts = routed_experts.clone()
        finally:
            trajectory.rollout_routed_experts = routed_experts
            # Delete before the queue write so the original is freed now, not after every
            # concurrent emit (abort, step end) has finished.
            self.trajectory_store.delete([trajectory_id])
        del trajectory, routed_experts
        write_task = asyncio.create_task(asyncio.to_thread(self.traj_queue.add, snapshot))
        del snapshot
        self._inflight_queue_write_futures.add(write_task)
        write_task.add_done_callback(self._inflight_queue_write_futures.discard)
        await asyncio.shield(write_task)
        if ds_index in self.traj_queue.group_rm_ds:
            await self._run_group_rm(prompt_id, ds_index)

    async def _run_group_rm(self, prompt_id: str, ds_index: int) -> None:
        """Score a prompt group with group_rm once this emit has completed it.

        Does nothing unless claim_group_rm hands over the group. The group stays
        invisible to queue consumers until commit_group_rm. A failed group_rm
        marks the whole group FAILED (dropped by the status filter).
        """
        trajs = self.traj_queue.claim_group_rm(prompt_id)
        if trajs is None:
            return
        dump_path = self.config.agentflow.dump_trajectory_path
        try:
            rewards = await self.ds_reward_fns[ds_index].group_rm(
                [copy.deepcopy(_active_chat(t)) for t in trajs],
                trajs[0].label,
                [t.model_dump() for t in trajs],
                max_tokens=int(self.ds_configs[ds_index].max_response_len_per_trajectory),
            )
            if len(rewards) != len(trajs) or not all(isinstance(r, Reward) for r in rewards):
                raise ValueError(f"group_rm must return {len(trajs)} Reward objects, got {rewards!r}")
        except asyncio.CancelledError:
            self.traj_queue.release_group_rm(prompt_id)
            raise
        except Exception as exc:
            logger.warning("[%s] group_rm failed, marking group FAILED: %s\n%s",
                           prompt_id, exc, traceback.format_exc())
            for traj in trajs:
                traj.status = TrajectoryStatus.FAILED
            if dump_path:
                self._dump_group_rm(prompt_id, trajs, dump_path, error=repr(exc))
            self.traj_queue.commit_group_rm(prompt_id, trajs)
            return
        for traj, reward in zip(trajs, rewards):
            traj.reward = reward.final_reward
            if reward.is_correct is not None:
                traj.is_correct = reward.is_correct
            if not reward.is_valid:
                traj.masked_out = True
            traj.metadata.update(reward.extra_info)
            traj.metadata[GROUP_RM_SCORED_KEY] = True
            n = len(traj.rollout_log_probs)
            if n > 0:
                token_rewards = [0.0] * n
                token_rewards[-1] = reward.final_reward
                traj.token_rewards = FloatSeq(token_rewards)
        if dump_path:
            self._dump_group_rm(prompt_id, trajs, dump_path, rewards=rewards)
        self.traj_queue.commit_group_rm(prompt_id, trajs)
        logger.info("[%s] group_rm rewards=%s", prompt_id, [r.final_reward for r in rewards])

    async def _reemit_existing(self, traj: Trajectory) -> Reward:
        """Re-emit an already-terminal trajectory (partial rollout resume)."""
        await self._release_sandbox(traj.trajectory_id)
        await self._emit_terminal_trajectory(traj)
        return Reward(final_reward=traj.reward, is_valid=traj.status is not TrajectoryStatus.FAILED)

    # -------------------------------------------------------------------------
    # Router session helpers
    # -------------------------------------------------------------------------

    async def _router_session_request(
        self, method: str, path: str, trajectory_id: str, attempt_id: int
    ) -> None:
        try:
            async with self._control_sem:
                resp = await self._control_client.request(
                    method, f"{self.router_url}{path}/{trajectory_id}/{attempt_id}"
                )
            if resp.status_code not in (status.HTTP_200_OK, status.HTTP_404_NOT_FOUND):
                logger.warning(
                    "[%s#%d] Unexpected status on router session %s %s: %s",
                    trajectory_id, attempt_id, method, path, resp.status_code,
                )
        except Exception as exc:
            logger.warning(
                "[%s#%d] Failed router session %s %s: %s",
                trajectory_id, attempt_id, method, path, exc,
            )
