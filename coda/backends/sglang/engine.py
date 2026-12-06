"""Rollout worker implementation for rollout inference.

This module provides a Ray actor wrapper around SGLang HTTP servers,
supporting distributed deployment, weight updates, and fault tolerance.
"""

import logging
import multiprocessing
import os
import secrets
import time
from typing import override

import requests
from omegaconf import DictConfig, ListConfig, OmegaConf
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import kill_process_tree
from sglang.srt.utils.auth import admin_auth_headers
from coda.backends.rollout_worker import RolloutWorker
from coda.backends.sglang.channel_loader import LOADER_FQN, encode_channel_meta
from coda.utils.logging_utils import redact_secrets
logger = logging.getLogger(__name__)

class SglangEngine(RolloutWorker):
    """Ray actor wrapper for SGLang HTTP server.

    Manages the lifecycle of SGLang inference engines, including
    initialization, health monitoring, weight updates, and shutdown.
    """
    @classmethod
    def runtime_env_vars(cls) -> dict:
        """Return runtime environment variables for the SGLang engine."""
        env_vars = {
            key: os.environ.get(key, default_val)
            for key, default_val in {
                "SGLANG_JIT_DEEPGEMM_PRECOMPILE": "false",
                "SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK": "false",
                "SGLANG_MEMORY_SAVER_CUDA_GRAPH": "true",
                "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT": "true",
                "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "false",
                "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE": "false",
                # Extend detokenizer watchdog timeout to survive weight-sync (NCCL broadcast
                # for large models can block the GPU for >20s, triggering the default 20s timeout).
                "SGLANG_HEALTH_CHECK_TIMEOUT": "300",

                "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1",
            }.items()
        }
        # SGLang refuses its admin routes (weight update, memory release) unless the server has an
        # admin key. One key per run: it is set in the driver's own environment, where the router
        # reads it, so every call and every engine (server and client side) gets the same key.
        os.environ.setdefault("SGLANG_ADMIN_API_KEY", secrets.token_urlsafe(32))
        env_vars["SGLANG_ADMIN_API_KEY"] = os.environ["SGLANG_ADMIN_API_KEY"]
        return env_vars

    @classmethod
    def validate_config(cls, config):
        sglang_args = config.rollout.sglang_args
        for _, replica_cfg in config.rollout.sglang_replicas.items():
            replica_cfg.sglang_args = OmegaConf.merge(sglang_args, replica_cfg.get("sglang_args", {}))

        # regular and (prefill or decode) are exclusive
        if config.rollout.sglang_replicas.regular.num_nodes > 0:
            assert config.rollout.sglang_replicas.prefill.num_nodes == 0
            assert config.rollout.sglang_replicas.decode.num_nodes == 0
        if config.rollout.sglang_replicas.regular.num_nodes == 0:
            assert config.rollout.sglang_replicas.prefill.num_nodes > 0
            assert config.rollout.sglang_replicas.decode.num_nodes > 0

        return config
    

    @override
    def init(
        self,
        dist_init_addr,
        port,
        nccl_port,
        host=None,
        disaggregation_bootstrap_port=None,
        router_ip=None,
        router_port=None,
    ):
        """Initialize the SGLang engine and launch the HTTP server.

        Args:
            dist_init_addr: Distributed initialization address.
            port: Server port.
            nccl_port: NCCL communication port.
            host: Host address.
            disaggregation_bootstrap_port: Port for prefill-decode disaggregation.
            router_ip: Router IP address.
            router_port: Router port.

        Returns:
            The worker URL registered with the router, or None if this node did not register.
        """
        self.router_ip = router_ip
        self.router_port = router_port

        server_args_dict = _compute_server_args(
            self.config,
            self.rank,
            dist_init_addr,
            nccl_port,
            host,
            port,
            self.worker_type,
            disaggregation_bootstrap_port,
            base_gpu_id=self.base_gpu_id,
            engine_args=self.engine_args,
            num_gpus_per_replica=self.num_gpus_per_replica,
        )

        self.node_rank = server_args_dict["node_rank"]
        self.tp_size = server_args_dict["tp_size"]
        self.server_host = server_args_dict["host"]
        self.server_port = server_args_dict["port"]

        return self._init_server(server_args_dict)

    def _init_server(self, server_args_dict, timeout: float = 30.0) -> str | None:
        """Initialize the SGLang server.

        Args:
            server_args_dict: Dictionary containing server configuration arguments.

        Returns:
            The worker URL registered with the router, or None if this node did not register.
        """
        logger.info(f"Launch HttpServerEngineAdapter at: {self.server_host}:{self.server_port}")
        server_args = ServerArgs(**server_args_dict)
        self.process = launch_server_process(server_args)

        if self.node_rank == 0 and self.router_ip and self.router_port:
            worker_url = f"http://{self.server_host}:{self.server_port}"
            payload = {
                "worker_url": worker_url,
            }
            if self.worker_type == "prefill":
                payload["bootstrap_port"] = server_args_dict["disaggregation_bootstrap_port"]
            # DP attention: report the attention-DP group count so the router can pin
            # each request to one via routed_dp_rank, instead of letting SGLang's
            # internal DataParallelController distribute. 1 = no DP attention.
            if server_args.attn_dp_size > 1:
                payload["dp_size"] = server_args.attn_dp_size
            response = requests.post(
                f"http://{self.router_ip}:{self.router_port}/add_worker",
                json=payload,
                timeout=timeout,
            )
            response.raise_for_status()
            return worker_url
        return None

    def _make_request(self, endpoint: str, payload: dict | None = None, timeout: float | None = None):
        """Make a POST request to the specified endpoint with the given payload.

        Args:
            endpoint: The API endpoint to call
            payload: The JSON payload to send (default: empty dict)
            timeout: Timeout for the request in seconds (falls back to 30.0)

        Returns:
            The JSON response from the server, or None on non-zero node_rank.
        """
        if self.node_rank != 0:
            return

        url = f"http://{self.server_host}:{self.server_port}/{endpoint}"
        response = requests.post(url, json=payload or {}, headers=admin_auth_headers(), timeout=timeout or 30.0)
        try:
            response.raise_for_status()
        except requests.exceptions.HTTPError as e:
            e.add_note(f"{response.text=}")
            raise
        return response.json()

    @override
    def health_generate(self, timeout: float = 5.0) -> bool:
        """Run /health_generate on the underlying SGLang HTTP server.

        Args:
            timeout: Timeout for the health request in seconds.

        Returns:
            True if the server responds with HTTP 200.

        Raises:
            requests.RequestException: If the request fails for any reason, including timeout.
        """
        if self.node_rank != 0:
            return True

        response = requests.get(
            f"http://{self.server_host}:{self.server_port}/health_generate",
            timeout=timeout,
        )
        response.raise_for_status()
        return True

    @override
    def get_engine_metrics(self) -> dict:
        """Return raw SGLang metrics for rollout extensions.

        Collects node-0 only. ``/get_server_info`` is tried first; ``/metrics``
        is a GET endpoint and is mounted only when ``enable_metrics=true``.
        Failures are debug-logged and never fail the training step.
        """
        if self.node_rank != 0:
            return {}

        base_url = f"http://{self.server_host}:{self.server_port}"
        result: dict = {}
        try:
            response = requests.get(
                f"{base_url}/get_server_info",
                headers=admin_auth_headers(),
                timeout=2.0,
            )
            if response.status_code == 200:
                result["server_info"] = response.json()
        except Exception as exc:
            logger.debug("Failed to fetch /get_server_info: %s", exc)

        try:
            response = requests.get(f"{base_url}/metrics", timeout=2.0)
            if response.status_code == 200:
                result["prometheus"] = response.text
        except Exception as exc:
            logger.debug("Failed to fetch /metrics: %s", exc)

        return result

    def _flush_cache(self, timeout: float = 30.0):
        """Flush the cache of the server."""
        if self.node_rank != 0:
            return
        # flush cache will not return status_code 200 when there are pending requests
        for _ in range(20):
            try:
                response = requests.get(
                    f"http://{self.server_host}:{self.server_port}/flush_cache",
                    headers=admin_auth_headers(),
                    timeout=timeout,
                )
                if response.status_code == 200:
                    break
                response.raise_for_status()
            except Exception as e:
                logger.info(f"Error flushing cache: {e}")
                time.sleep(1)
                continue
        else:
            raise TimeoutError("Timeout while flushing cache.")

    @override
    def shutdown(self):
        """Shutdown the SGLang engine and clean up resources.

        Removing the worker from the router is not done here: ReplicaGroup.kill_engine does it
        before calling this, so it does not depend on this actor still responding.
        """
        logger.info(f"Shutdown engine {self.server_host}:{self.server_port}...")
        if self.process is not None:
            kill_process_tree(self.process.pid)


    @override
    def update_weights_from_channel(self, meta_dict: dict, selector: str = "target"):
        """Pull new weights over the already-established transfer-mesh channel.

        The weights arrive through SGLang's /update_weights_from_tensor with the
        channel loader as load_format; the request only carries the ChannelMeta.
        It runs inside a begin/end_weight_update session, whose end re-derives the
        kernel layouts (e.g. MXFP8 swizzled scales) from the freshly loaded weights.

        Args:
            meta_dict: The ChannelMeta dict, plus the ``weight_version`` label.
            selector: Single SGLang weight-update selector: target, draft, or all.
        """
        if selector not in ("target", "draft", "all"):
            raise ValueError(f"Invalid weight-update selector {selector!r}")
        meta_dict = dict(meta_dict)
        weight_version = meta_dict.pop("weight_version")
        # Ensure the prefix/KV cache computed under the old weights is dropped before
        # the new weights take effect. The colocate offload path (release_memory_occupation)
        # already flushed and set the marker; in that case we skip the redundant flush here.
        # The fully-async path does not offload, so it flushes on demand. Either way the
        # marker is cleared afterwards so the next version flushes exactly once.
        if not self._cache_flushed:
            self._flush_cache()
        # The selector is single-valued. "target" avoids the draft runner waiting for a
        # second weight stream that the trainer never sends; "all" expects the trainer to
        # send target+draft tensors in one stream.
        self._make_request("begin_weight_update", {"selector": selector}, timeout=600.0)
        try:
            result = self._make_request(
                "update_weights_from_tensor",
                {
                    "serialized_named_tensors": encode_channel_meta(meta_dict, self.tp_size),
                    "load_format": LOADER_FQN,
                    "selector": selector,
                    "weight_version": weight_version,
                },
                timeout=600.0,
            )
        finally:
            # Always close the session, or the next begin_weight_update is rejected.
            self._make_request("end_weight_update", {}, timeout=600.0)
        self._cache_flushed = False
        return result

    @override
    def release_memory_occupation(self, tags: list[str] = None):
        """Release memory occupation for offloading.

        Args:
            tags: Memory tags to release (e.g. kv_cache, cuda_graph). None releases all.
        """
        self._flush_cache()
        self._cache_flushed = True
        return self._make_request(
            "release_memory_occupation",
            {"tags": tags},
            timeout=180.0,
        )

    @override
    def resume_memory_occupation(self, tags: list[str] = None):
        """Resume memory occupation after offloading.

        Args:
            tags: Available tags for multi-stage resume: weights, kv_cache.
        """
        return self._make_request(
            "resume_memory_occupation",
            {"tags": tags},
            timeout=180.0,
        )

def _compute_server_args(
    config,
    rank,
    dist_init_addr,
    nccl_port,
    host,
    port,
    worker_type: str = "regular",
    disaggregation_bootstrap_port: int | None = None,
    base_gpu_id: int | None = None,
    engine_args: dict | None = None,
    num_gpus_per_replica: int | None = None,
):
    """Compute SGLang server arguments from configuration.

    Args:
        config: Configuration arguments.
        rank: The engine rank.
        dist_init_addr: Distributed initialization address.
        nccl_port: NCCL communication port.
        host: Server host address.
        port: Server port.
        worker_type: Worker type ("regular", "prefill", or "decode").
        disaggregation_bootstrap_port: Port for prefill-decode disaggregation.
        base_gpu_id: Base GPU ID for this engine.
        engine_args: SGLang server arguments.
        num_gpus_per_replica: Number of GPUs per replica.

    Returns:
        dict: Dictionary of SGLang ServerArgs.
    """
    nnodes = max(1, num_gpus_per_replica // config.rollout.num_gpus_per_node)
    node_rank = rank % nnodes
    kwargs = {
        "trust_remote_code": True,
        "random_seed": 42 + rank,
        # memory
        "enable_memory_saver": config.colocate,
        "model_path": config.hf_model_path,
        # distributed
        "host": host,
        "port": port,
        "nccl_port": nccl_port,
        "nnodes": nnodes,
        "node_rank": node_rank,
        "dist_init_addr": dist_init_addr,
        "gpu_id_step": 1,
        "base_gpu_id": base_gpu_id,
        # parallel
        "tp_size": num_gpus_per_replica // engine_args.get("pp_size", 1),
        # always skip warmup to prevent warmup timeout.
        "skip_server_warmup": True,
        # always enable draft weights cpu backup so that we run training without mtp weights.
        "enable_draft_weights_cpu_backup": True,
        "enable_return_routed_experts": config.trainer.use_rollout_routing_replay,
        "enable_fp32_lm_head": config.trainer.use_fp32_lm_head,
        "dtype": "auto",
        "enable_multimodal": config.multimodal.enable,
        # Allow-list of loaders a request may name as load_format; update_weights_from_channel uses this one.
        "custom_weight_loader": [LOADER_FQN],
    }
    if config.colocate:
        # Breakable CUDA graph is not compatible with memory saver mode
        kwargs["disable_prefill_cuda_graph"] = True

    if worker_type == "prefill":
        kwargs["disaggregation_mode"] = "prefill"
        kwargs["load_balance_method"] = "round_robin"
        assert (
            disaggregation_bootstrap_port is not None
        ), "disaggregation_bootstrap_port must be set for prefill worker"
        kwargs["disaggregation_bootstrap_port"] = disaggregation_bootstrap_port
    elif worker_type == "decode":
        kwargs["disaggregation_mode"] = "decode"
        kwargs["prefill_round_robin_balance"] = True

    for key, value in engine_args.items():
        # Nested sglang_args (e.g. engram_config) arrive as OmegaConf nodes; ServerArgs wants plain dicts/lists.
        if isinstance(value, (DictConfig, ListConfig)):
            value = OmegaConf.to_container(value, resolve=True)
        kwargs[key] = value

    # sglang_args is a verbatim ServerArgs passthrough and may carry api_key.
    logger.info("sglang kwargs: %s", redact_secrets(kwargs))

    return kwargs

def _run_server(server_args: ServerArgs):
    """Entrypoint of the spawned SGLang server process.

    Args:
        server_args: ServerArgs containing the server configuration.
    """
    from sglang.srt.entrypoints import http_server

    # SGLang posts /freeze_gc from its warmup thread, which runs during FastAPI lifespan
    # startup, i.e. before uvicorn binds the port. With skip_server_warmup there is no
    # retry loop ahead of it, so it always fails with ECONNREFUSED. _wait_server_healthy
    # does it instead, once the server is known to serve.
    if hasattr(http_server, "_freeze_gc_after_server_warmup"):
        http_server._freeze_gc_after_server_warmup = lambda *_, **__: None

    http_server.launch_server(server_args)

def launch_server_process(server_args: ServerArgs) -> multiprocessing.Process | None:
    """Launch a SGLang HTTP server in a separate process.

    Args:
        server_args: ServerArgs containing the server configuration.

    Returns:
        multiprocessing.Process: The server process, or None for non-master nodes.
    """
    multiprocessing.set_start_method("spawn", force=True)
    p = multiprocessing.Process(target=_run_server, args=(server_args,))
    p.start()

    if server_args.node_rank != 0:
        return None

    _wait_server_healthy(
        base_url=server_args.url(),
        api_key=server_args.api_key,
        is_process_alive=lambda: p.is_alive(),
    )

    return p

def _wait_server_healthy(base_url, api_key, is_process_alive):
    """Wait for the SGLang server to become healthy and ready.

    Args:
        base_url: The base URL of the server.
        api_key: The API key for authentication.
        is_process_alive: Callable to check if the server process is alive.

    Raises:
        Exception: If the server process terminates unexpectedly.
    """
    headers = {
        "Content-Type": "application/json; charset=utf-8",
        "Authorization": f"Bearer {api_key}",
    }
    # /flush_cache and /freeze_gc are admin routes: with an admin key set they accept only that key.
    admin_headers = {**headers, **admin_auth_headers()}

    with requests.Session() as session:
        while True:
            try:
                response = session.get(f"{base_url}/health_generate", headers=headers)
                if response.status_code == 200:
                    break
            except requests.RequestException:
                logger.info("Health generate request failed, retrying...")
                pass

            if not is_process_alive():
                raise Exception("Server process terminated unexpectedly.")

            time.sleep(2)

        # use flush_cache to make sure the working queue is empty, so that we can do offload
        while True:
            try:
                response = session.get(f"{base_url}/flush_cache", headers=admin_headers)
                if response.status_code == 200:
                    break

            except requests.RequestException:
                logger.info("Flush cache request failed, retrying...")
                pass

            if not is_process_alive():
                raise Exception("Server process terminated unexpectedly.")

            time.sleep(2)

        # SGLang's own post-warmup freeze_gc is disabled in _run_server; do it here,
        # where the server is known to be serving.
        try:
            response = session.post(f"{base_url}/freeze_gc", headers=admin_headers, timeout=30)
            response.raise_for_status()
        except requests.RequestException as e:
            logger.warning("freeze_gc failed, GC stays unfrozen: %s", e)
