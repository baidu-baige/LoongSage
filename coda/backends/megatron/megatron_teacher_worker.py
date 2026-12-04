"""Megatron-backed OPD teacher worker."""

from __future__ import annotations

import logging
import random
from functools import partial
from typing import get_type_hints

import numpy as np
import ray
import torch
from megatron.bridge import AutoBridge
from megatron.core import parallel_state as mpu
from megatron.core.tensor_parallel import model_parallel_cuda_manual_seed
from omegaconf import DictConfig, OmegaConf

from coda.backends.megatron.model import forward_teacher
from coda.algorithms.kl_policy import (
    PerTeacherCollector,
    build_kl_policies,
    is_per_teacher_field,
)
from coda.backends.megatron.data import (
    concat_rollout_batch,
    slice_rollout_batch,
    get_data_iterator,
    group_rollout_batch,
)
from coda.backends.memory_pool import build_memory_pool
from coda.backends.teacher_worker import TeacherWorker as BaseTeacherWorker
from coda.utils.memory_utils import clear_memory
from coda.utils.multimodal_tensors import move_image_table_to_device
from coda.utils.multimodal_config import validate_vlm_parallel_config
from coda.backends.megatron.checkpoint import load_model_weights
import coda.backends.megatron.monkey_patch  # noqa: F401  # apply patches before any Megatron usage
from coda.backends.megatron.mixed_precision import KeepFP32Module
from coda.utils.checkpoint_utils import resolve_dist_ckpt_dir
from coda.utils.tracking import configure_tracking
from coda.utils.types import RolloutBatch, convert_overrides
from coda.utils.tensor_backuper import TensorBackuper

logger = logging.getLogger(__name__)


class MegatronTeacherWorker(BaseTeacherWorker):
    """Per-GPU Ray actor that manages OPD teacher model inference."""

    def __init__(self, world_size: int, rank: int, teacher_index_list: list[int]):
        super().__init__(world_size, rank, teacher_index_list)
        self.model: list | None = None
        self.bridge: AutoBridge | None = None
        self.active_teacher_idx: int | None = None
        self.kl_policies: dict = {}
        self.memory_pool = None
        self._weights_backuper: TensorBackuper | None = None

    @classmethod
    def validate_config(cls, config: DictConfig) -> DictConfig:
        """Validate and derive OPD Megatron teacher config."""
        if "opd" not in config:
            raise ValueError("Missing opd config for TeacherWorker")
        if "model" not in config.opd:
            raise ValueError("Missing opd.model config for TeacherWorker")

        config.opd.model.variable_seq_lengths = True
        config.opd.model.moe_token_dispatcher_type = "alltoall"
        config.opd.model.calculate_per_token_loss = True
        config.opd.model.moe_router_load_balancing_type = "none"

        if config.opd.model.bf16:
            config.opd.model.params_dtype = "torch.bfloat16"
        elif config.opd.model.fp16:
            config.opd.model.params_dtype = "torch.float16"

        config.opd.model.sequence_parallel = int(config.opd.model.tensor_model_parallel_size) > 1
        if config.opd.model.sequence_parallel:
            config.opd.env_vars["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
        if (
            config.opd.model.virtual_pipeline_model_parallel_size is not None
            and config.opd.model.virtual_pipeline_model_parallel_size > 1
        ):
            config.opd.model.overlap_p2p_comm = True
        config.opd.model.batch_p2p_comm = not config.opd.model.overlap_p2p_comm

        for teacher in config.opd.teachers:
            validate_vlm_parallel_config(config, config.opd.model, teacher.get("hf_path"))
        return config

    def init(self, config: DictConfig, master_addr: str, master_port: int):
        """Initialize distributed groups and load all assigned teachers."""
        super().init(config, master_addr, master_port)
        self.memory_pool = build_memory_pool(config)

        configure_tracking(config)

        mpu.initialize_model_parallel(
            tensor_model_parallel_size=config.opd.model.tensor_model_parallel_size,
            pipeline_model_parallel_size=config.opd.model.pipeline_model_parallel_size,
            virtual_pipeline_model_parallel_size=config.opd.model.virtual_pipeline_model_parallel_size,
            context_parallel_size=config.opd.model.context_parallel_size,
            expert_model_parallel_size=config.opd.model.expert_model_parallel_size,
            expert_tensor_parallel_size=config.opd.model.expert_tensor_parallel_size,
        )
        logger.info(
            "[Teacher rank %s] parallel groups initialized: TP=%s PP=%s EP=%s CP=%s ETP=%s VP=%s",
            self.rank,
            mpu.get_tensor_model_parallel_world_size(),
            mpu.get_pipeline_model_parallel_world_size(),
            mpu.get_expert_model_parallel_world_size(),
            mpu.get_context_parallel_world_size(),
            mpu.get_expert_tensor_parallel_world_size(),
            mpu.get_virtual_pipeline_model_parallel_world_size(),
        )

        seed = config.seed
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        model_parallel_cuda_manual_seed(seed)

        # Build ds_index -> teacher_idx mapping from config
        teacher_name_to_idx: dict[str, int] = {}
        for t_idx, t_cfg in enumerate(config.opd.teachers):
            t_cfg_name = t_cfg.name
            teacher_name_to_idx[t_cfg_name] = t_idx

        self.ds_to_teacher_idx: dict[int, int] = {}
        for ds_idx, ds_cfg in enumerate(config.data_sources):
            t_name = ds_cfg.teacher_name
            if not t_name:
                raise ValueError(
                    f"data_sources[{ds_idx}].teacher_name is empty. "
                    f"When OPD is enabled, every data_source must specify a teacher_name."
                )
            if t_name not in teacher_name_to_idx:
                raise ValueError(
                    f"data_sources[{ds_idx}].teacher_name='{t_name}' not found in opd.teachers. "
                    f"Available: {list(teacher_name_to_idx.keys())}"
                )
            self.ds_to_teacher_idx[ds_idx] = teacher_name_to_idx[t_name]
        logger.info("[Teacher rank %s] ds_to_teacher_idx: %s", self.rank, self.ds_to_teacher_idx)

        # Load first teacher to initialize model structure
        self._load_teacher_model(self.teacher_index_list[0])
        self.kl_policies = build_kl_policies(self.config)
        # Policies needing fields from every teacher switch compute_teacher to
        # broadcast mode (every teacher runs on every row).
        self._broadcast_policies = [p for p in self.kl_policies.values() if p.need_all_teachers()]
        self._routed_policies = [p for p in self.kl_policies.values() if not p.need_all_teachers()]

        # Holds one CPU snapshot per teacher: used for teacher switching and offload.
        self._weights_backuper = TensorBackuper(
            source_getter=lambda: (
                (f"chunk{i}.{name}", param)
                for i, m in enumerate(self.model)
                for name, param in m.named_parameters()
            ),
        )
        if len(self.teacher_index_list) > 1:
            self._weights_backuper.backup(str(self.teacher_index_list[0]))

            # Load and backup remaining teachers (reuse model structure)
            for teacher_idx in self.teacher_index_list[1:]:
                self._load_teacher_weights(teacher_idx)
                self._weights_backuper.backup(str(teacher_idx))
                self.active_teacher_idx = teacher_idx

    def _load_teacher_model(self, teacher_idx: int):
        """Load the first teacher model (full initialization with TP/PP, no DDP).

        ``hf_path`` is always required: the bridge builds the Megatron model from
        its config.json, which a dist checkpoint directory does not contain. When
        ``checkpoint_path`` is also set the weights come from that checkpoint and
        the HF weight read is skipped, mirroring how the student resumes.
        """
        hf_path = self.config.opd.teachers[teacher_idx].hf_path
        if not hf_path:
            raise ValueError(f"Missing hf_path for teacher {teacher_idx}")
        ckpt_dir = resolve_dist_ckpt_dir(
            self.config.opd.teachers[teacher_idx].get("dist_ckpt_path"),
            f"opd.teachers[{teacher_idx}].dist_ckpt_path",
        )

        self.bridge = AutoBridge.from_hf_pretrained(hf_path)
        model_config = self.bridge.get_model_config()
        # Flat setattr routes each field to the outer config or its nested transformer config and
        # raises on names neither declares; outer-config hints win on shared names.
        hints = {**get_type_hints(type(model_config.transformer)), **get_type_hints(type(model_config))}
        for k, v in convert_overrides(OmegaConf.to_container(self.config.opd.model), hints).items():
            setattr(model_config, k, v)
        self.model = self.bridge.get_model(
            model_config,
            load_weights=ckpt_dir is None,
            wrap_with_ddp=False,
            mixed_precision_wrapper=partial(KeepFP32Module, self.config.megatron.keep_fp32_weights),
        )
        if ckpt_dir:
            # load_weights=False left randomly initialized real tensors; overwrite
            # them wholesale, same as the student's resume path.
            load_model_weights(self.model, ckpt_dir)
        self.active_teacher_idx = teacher_idx
        logger.info(
            "[Teacher rank %s] teacher %s loaded (source=%s)",
            self.rank, teacher_idx, f"ckpt:{ckpt_dir}" if ckpt_dir else f"hf:{hf_path}",
        )

    def _load_teacher_weights(self, teacher_idx: int):
        """Overwrite the live model's weights with teacher *teacher_idx*'s."""
        teacher = self.config.opd.teachers[teacher_idx]
        ckpt_dir = resolve_dist_ckpt_dir(
            teacher.get("dist_ckpt_path"), f"opd.teachers[{teacher_idx}].dist_ckpt_path"
        )
        if ckpt_dir:
            load_model_weights(self.model, ckpt_dir)
        else:
            self.bridge.load_hf_weights(self.model, teacher.hf_path)
        logger.info(
            "[Teacher rank %s] teacher %s weights loaded (source=%s)",
            self.rank, teacher_idx,
            f"ckpt:{ckpt_dir}" if ckpt_dir else f"hf:{teacher.hf_path}",
        )

    @torch.no_grad()
    def switch(self, teacher_idx):
        """Switch current teacher model parameters to another one."""
        if self.active_teacher_idx == teacher_idx:
            return
        self._weights_backuper.restore(str(teacher_idx))
        self.active_teacher_idx = teacher_idx
        clear_memory()

    @torch.no_grad()
    def onload(self):
        """Reload teacher model params to GPU from CPU pinned memory."""
        self._weights_backuper.restore(str(self.active_teacher_idx))

    @torch.no_grad()
    def offload(self):
        """Backup active teacher weights to CPU and free GPU memory."""
        # Teacher weights are frozen, so an existing snapshot of the active teacher stays valid.
        tag = str(self.active_teacher_idx)
        if tag not in self._weights_backuper.backup_tags:
            self._weights_backuper.backup(tag)
        self._weights_backuper.release()
        clear_memory()
    
    def compute_teacher(self, rollout_data_ref):
        """Orchestrate teacher forward for all assigned teachers on this worker.

        All ranks participate in forward (PP/TP communication requires this).
        Only output-rank workers (last-PP + TP0 + CP0) organize results by
        train_dp_rank and ray.put them; non-output-rank workers return ``{}``.

        In broadcast mode (some policy ``need_all_teachers()``), every teacher
        of this group runs on every row: the routed rows of each teacher still
        form the usual (primary) output, while the per-teacher fields of
        all rows go into a separate aux batch (``seq_index``,
        ``train_dp_ranks`` and ``<field>@<teacher_idx>`` fields).

        Returns:
            ``dict[int, list[ray.ObjectRef]]`` — keyed by ``train_dp_rank``.
            Each ref resolves to a ``RolloutBatch`` with the subset of
            trajectories destined for that train DP rank: the primary batch has
            ``seq_index``, ``teacher_idx``, ``train_dp_ranks`` plus per-token
            teacher outputs (e.g. log-probs, top-k log-probs); in broadcast
            mode an aux batch follows.
        """
        rollout_data = self._fetch_rollout_data(rollout_data_ref)
        self._attach_teacher_idx(rollout_data)
        broadcast = bool(self._broadcast_policies)

        if broadcast:
            teacher_batches = (
                {t: rollout_data for t in self.teacher_index_list} if rollout_data["seq_index"] else {}
            )
        else:
            teacher_batches = group_rollout_batch(
                rollout_data, "teacher_idx", allowed_keys=self.teacher_index_list,
            )

        if not teacher_batches:
            logger.info("[Teacher rank %s] compute_teacher: no teacher_batches, returning empty", self.rank)
            return {}

        # Process active teacher first to avoid unnecessary weight switch
        ordered_teachers = [self.active_teacher_idx] if self.active_teacher_idx in teacher_batches else []
        ordered_teachers += [t for t in teacher_batches if t != self.active_teacher_idx]
        is_output = self._is_output_rank()

        # All ranks execute forward (PP/TP communication requires all ranks to participate)
        # Accumulate per-teacher results into combined within the same loop on output ranks
        combined: RolloutBatch | None = None
        aux: RolloutBatch | None = None
        for teacher_idx in ordered_teachers:
            batch = teacher_batches[teacher_idx]
            policies = self._routed_policies + [
                PerTeacherCollector(p, teacher_idx) for p in self._broadcast_policies
            ]
            result = self._run_single_teacher(batch, teacher_idx, policies)
            logger.info("[Teacher rank %s] compute_teacher: teacher %s forward done", self.rank, teacher_idx)

            if not is_output:
                continue

            if broadcast:
                # Every teacher ran on the same rows, so aux fields are row-aligned.
                if aux is None:
                    aux = {"seq_index": batch["seq_index"], "train_dp_ranks": batch["train_dp_ranks"]}
                for key in [k for k in result if is_per_teacher_field(k)]:
                    aux[key] = result.pop(key)
                # Primary output keeps only the rows routed to this teacher.
                rows = [i for i, t in enumerate(batch["teacher_idx"]) if t == teacher_idx]
                if not rows:
                    continue
                result = {k: [v[i] for i in rows] for k, v in result.items()}
                batch = {k: [batch[k][i] for i in rows] for k in ("seq_index", "train_dp_ranks")}

            n = len(batch["seq_index"])
            result["seq_index"] = batch["seq_index"]
            result["teacher_idx"] = [teacher_idx] * n
            result["train_dp_ranks"] = batch["train_dp_ranks"]

            if combined is None:
                combined = {key: [] for key in result}
            for key, values in result.items():
                combined[key].extend(values)

        if not is_output:
            return {}

        refs: dict[int, list] = {}
        for part in (combined, aux):
            if part is None:
                continue
            for rank, data in group_rollout_batch(part, "train_dp_ranks").items():
                refs.setdefault(rank, []).append(ray.put(data))
        return refs

    # ------------------------------------------------------------------
    # compute_teacher helpers
    # ------------------------------------------------------------------

    def _fetch_rollout_data(self, rollout_data_ref) -> RolloutBatch:
        """Fetch the rollout data shard(s) that this DP rank should process.

        The returned batch has trajectory-aligned bookkeeping fields embedded:
            - train_dp_ranks[i]: train DP rank that sequence i originated from
            - seq_index[i]:      position of sequence i within its original train DP shard
        """
        train_dp = len(rollout_data_ref)
        dp_size = mpu.get_data_parallel_world_size()
        dp_rank = mpu.get_data_parallel_rank()

        if train_dp == dp_size:
            data = ray.get(rollout_data_ref[dp_rank].ref)
            n = len(data["tokens"])
            data["train_dp_ranks"] = [dp_rank] * n
            data["seq_index"] = list(range(n))
        elif train_dp > dp_size:
            shards_per_dp = train_dp // dp_size
            start = dp_rank * shards_per_dp
            shards = []
            for i in range(start, start + shards_per_dp):
                shard = ray.get(rollout_data_ref[i].ref)
                n = len(shard["tokens"])
                shard["train_dp_ranks"] = [i] * n
                shard["seq_index"] = list(range(n))
                shards.append(shard)
            data = concat_rollout_batch(shards)
        else:
            ranks_per_shard = dp_size // train_dp
            source_idx = dp_rank // ranks_per_shard
            local_rank = dp_rank % ranks_per_shard
            shard = ray.get(rollout_data_ref[source_idx].ref)
            n = len(shard["tokens"])
            shard["train_dp_ranks"] = [source_idx] * n
            shard["seq_index"] = list(range(n))
            data = slice_rollout_batch(shard, ranks_per_shard, local_rank)

        return data

    def _attach_teacher_idx(self, rollout_data: RolloutBatch):
        """Annotate each trajectory with its teacher_idx based on ds_indices."""
        teacher_idx_list: list[int] = []
        for ds_idx in rollout_data["ds_indices"]:
            t_idx = self.ds_to_teacher_idx.get(int(ds_idx))
            if t_idx is None:
                raise ValueError(
                    f"ds_index={ds_idx} not found in ds_to_teacher_idx mapping: {self.ds_to_teacher_idx}"
                )
            teacher_idx_list.append(t_idx)
        rollout_data["teacher_idx"] = teacher_idx_list


    def _is_output_rank(self) -> bool:
        """True for TP-rank-0, CP-rank-0 on the last pipeline stage (one per DP rank)."""
        return (mpu.is_pipeline_last_stage() and
                mpu.get_tensor_model_parallel_rank() == 0 and
                mpu.get_context_parallel_rank() == 0)

    @torch.no_grad()
    def _run_single_teacher(self, rollout_data, teacher_idx: int, policies: list) -> dict[str, list[torch.Tensor]]:
        """Run a single teacher forward pass. Auto-switches weights if needed.

        Rows are per-Segment (the source flattens at ``put_dp_shards_to_ray``), so
        each Segment is its own packed sequence — attention never crosses Segment
        boundaries, matching how the tokens were produced at rollout time.

        Args:
            policies: KL policies whose ``collect_teacher`` drive this forward.

        Returns:
            On the last PP stage: per-Segment teacher outputs (e.g. teacher_entropy,
            teacher_log_probs, teacher_topk_*). On other stages: empty dict.
        """
        if self.active_teacher_idx != teacher_idx:
            self.switch(teacher_idx)

        self._move_rollout_data_to_device(rollout_data)

        for module in self.model:
            module.eval()

        data_iterator, num_microbatches_list = get_data_iterator(
            self.config.trainer, self.model, rollout_data, use_single_mini_batch=True
        )

        return forward_teacher(self.config, self.model, data_iterator, num_microbatches_list[0],
                               policies=policies)

    def _move_rollout_data_to_device(self, rollout_data: RolloutBatch):
        """Move core tensor fields to the current CUDA device for teacher forward."""
        device = torch.cuda.current_device()
        for field in ("tokens", "loss_masks", "rollout_log_probs"):
            if rollout_data.get(field):
                rollout_data[field] = [t.to(device) for t in rollout_data[field]]

        if rollout_data.get("image_table"):
            rollout_data["image_table"] = move_image_table_to_device(rollout_data["image_table"], device)
        return rollout_data






