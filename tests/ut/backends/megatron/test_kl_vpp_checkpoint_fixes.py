"""CPU unit tests for the 6 Megatron KL / VPP / checkpoint bug fixes.

Mocks ``megatron.*``, ``transformer_engine``, ``nvidia_resiliency_ext``, and
``torch.distributed`` primitives when Megatron-Core is not installed so these
tests run on CPU-only environments as well as full GPU CI.
"""

from __future__ import annotations

import importlib
import math
import sys
import types
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf


@contextmanager
def _stub_megatron_modules():
    """Insert minimal stubs into sys.modules only for missing Megatron deps."""
    added_or_replaced: dict[str, object | None] = {}

    def _ensure_pkg(name: str, attrs: dict | None = None):
        if name in sys.modules:
            return sys.modules[name]
        try:
            return importlib.import_module(name)
        except ImportError:
            mod = types.ModuleType(name)
            if attrs:
                for k, v in attrs.items():
                    setattr(mod, k, v)
            added_or_replaced[name] = None
            sys.modules[name] = mod
            if "." in name:
                parent_name, child = name.rsplit(".", 1)
                parent = _ensure_pkg(parent_name)
                setattr(parent, child, mod)
            return mod

    try:
        # When Megatron-Core is not installed, avoid running coda/backends/megatron/__init__.py
        # (which imports MegatronTrainWorker / megatron-bridge) by registering the package path.
        if "coda.backends.megatron" not in sys.modules:
            import pathlib
            import coda.backends  # ensure parent packages are loaded
            pkg = types.ModuleType("coda.backends.megatron")
            pkg.__path__ = [
                str(pathlib.Path(__file__).resolve().parents[4] / "coda" / "backends" / "megatron")
            ]
            pkg.__package__ = "coda.backends.megatron"
            added_or_replaced["coda.backends.megatron"] = None
            sys.modules["coda.backends.megatron"] = pkg
            setattr(coda.backends, "megatron", pkg)

        # Megatron-Core stubs
        _ensure_pkg("megatron")
        _ensure_pkg("megatron.core")
        _ensure_pkg("megatron.core.parallel_state", {
            "get_tensor_model_parallel_group": lambda: None,
            "get_tensor_model_parallel_rank": lambda: 0,
            "get_tensor_model_parallel_world_size": lambda: 1,
            "get_context_parallel_group": lambda: None,
            "get_context_parallel_rank": lambda: 0,
            "get_context_parallel_world_size": lambda: 1,
            "get_data_parallel_group": lambda: None,
            "get_data_parallel_rank": lambda: 0,
            "get_pipeline_model_parallel_rank": lambda: 0,
            "is_pipeline_last_stage": lambda: True,
        })

        def _calc_logits_max(vocab_parallel_logits):
            logits_max = torch.max(vocab_parallel_logits, dim=-1)[0]
            return vocab_parallel_logits, logits_max

        _ensure_pkg("megatron.core.fusions")
        _ensure_pkg("megatron.core.fusions.fused_cross_entropy", {
            "calculate_logits_max": _calc_logits_max,
            "fused_vocab_parallel_cross_entropy": MagicMock(),
        })

        class _VocabUtility:
            @staticmethod
            def vocab_range_from_per_partition_vocab_size(per_partition_vocab_size, rank, world_size):
                index_f = rank * per_partition_vocab_size
                index_l = index_f + per_partition_vocab_size
                return index_f, index_l

        _ensure_pkg("megatron.core.tensor_parallel", {
            "get_cuda_rng_tracker": MagicMock(),
        })
        _ensure_pkg("megatron.core.tensor_parallel.utils", {
            "VocabUtility": _VocabUtility,
        })

        class _PackedSeqParams:
            def __init__(self, **kwargs):
                for k, v in kwargs.items():
                    setattr(self, k, v)

        _ensure_pkg("megatron.core.packed_seq_params", {
            "PackedSeqParams": _PackedSeqParams,
        })
        _ensure_pkg("megatron.core.transformer")
        _ensure_pkg("megatron.core.transformer.transformer_config", {
            "TransformerConfig": MagicMock(),
        })
        _ensure_pkg("megatron.core.transformer.transformer_layer", {
            "TransformerLayer": MagicMock(),
        })
        _ensure_pkg("megatron.core.transformer.moe")
        _ensure_pkg("megatron.core.transformer.moe.router_replay", {
            "RouterReplay": MagicMock(),
            "RouterReplayAction": MagicMock(),
        })
        _ensure_pkg("megatron.core.context_parallel_layout")
        _ensure_pkg("megatron.core.context_parallel_layout.routes", {
            "prebuild_thd_cp_partition_routes": MagicMock(),
        })
        _ensure_pkg("megatron.core.utils", {
            "get_model_config": MagicMock(),
            "get_attr_wrapped_model": lambda m, attr: getattr(m, attr),
            "unwrap_model": lambda m: m,
        })
        _ensure_pkg("megatron.core.optimizer", {"MegatronOptimizer": MagicMock()})
        _ensure_pkg("megatron.core.pipeline_parallel")
        _ensure_pkg("megatron.core.pipeline_parallel.schedules", {
            "get_forward_backward_func": MagicMock(),
        })
        _ensure_pkg("megatron.core.optimizer_param_scheduler", {
            "OptimizerParamScheduler": MagicMock(),
        })
        _ensure_pkg("megatron.core.distributed", {
            "DistributedDataParallel": MagicMock(),
        })
        _ensure_pkg("megatron.core.dist_checkpointing")
        _ensure_pkg("megatron.core.dist_checkpointing.strategies")
        _ensure_pkg("megatron.core.dist_checkpointing.strategies.fully_parallel", {
            "FullyParallelLoadStrategyWrapper": MagicMock(),
            "FullyParallelSaveStrategyWrapper": MagicMock(),
        })
        _ensure_pkg("megatron.core.dist_checkpointing.serialization", {
            "TorchDistSaveShardedStrategy": MagicMock(),
            "TorchDistLoadShardedStrategy": MagicMock(),
        })
        _ensure_pkg("megatron.core.dist_checkpointing.mapping", {
            "ShardedObject": MagicMock(),
        })

        # TE & nvidia_resiliency_ext & ray stubs (imported by checkpoint.py / data.py)
        _ensure_pkg("ray")
        _ensure_pkg("transformer_engine")
        _ensure_pkg("nvidia_resiliency_ext")
        _ensure_pkg("nvidia_resiliency_ext.checkpointing")
        _ensure_pkg("nvidia_resiliency_ext.checkpointing.async_ckpt")
        _ensure_pkg("nvidia_resiliency_ext.checkpointing.async_ckpt.core", {
            "AsyncCallsQueue": MagicMock,
        })
        yield
    finally:
        for name, prev in added_or_replaced.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


# ── 1. VocabParallelTopkJSD.backward mask test ───────────────────────────────

@pytest.mark.parametrize("include_local_zero", [False, True])
def test_vocab_parallel_topk_jsd_backward_masks_out_of_vocab(include_local_zero):
    """Out-of-partition top-k indices (clamped to 0) must not overwrite A_2d[:, 0]."""
    with _stub_megatron_modules():
        import coda.backends.megatron.vocab_parallel_kl as vpkl

        # TP=2, partition_vocab_size=4 (total vocab=8):
        # rank 0 owns [0, 4), rank 1 owns [4, 8)
        tp_size = 2
        part_v = 4
        beta = 0.5
        torch.manual_seed(42)

        full_student = torch.randn(3, part_v * tp_size, dtype=torch.float64)
        # Token 0: topk in rank 1 only -> all out-of-vocab on rank 0
        # Token 1: mixed rank 0 and rank 1
        # Token 2: topk in rank 0 only
        if include_local_zero:
            topk_indices = torch.tensor([[4, 5], [0, 6], [0, 2]], dtype=torch.long)
        else:
            topk_indices = torch.tensor([[4, 5], [1, 6], [1, 2]], dtype=torch.long)
        topk_logps = torch.tensor([[-0.5, -1.2], [-0.4, -1.5], [-0.3, -1.1]], dtype=torch.float64)
        grad_out = torch.tensor([1.0, 0.7, 1.3], dtype=torch.float64)

        # Compute full-vocab reference gradient using exact same JSD formula
        eps = 1e-10
        one_minus_beta = 1.0 - beta
        ref_logits = full_student.clone().detach().requires_grad_(True)
        Q_ref = F.softmax(ref_logits, dim=-1)
        P_topk_ref = torch.exp(topk_logps)
        Q_topk_ref = Q_ref.gather(-1, topk_indices)
        M_topk_ref = beta * P_topk_ref + one_minus_beta * Q_topk_ref
        kl_p_m = (P_topk_ref * (topk_logps - torch.log(M_topk_ref + eps))).sum(-1)
        kl_q_m_topk = (Q_topk_ref * (torch.log(Q_topk_ref + eps) - torch.log(M_topk_ref + eps))).sum(-1)
        kl_q_m_rest = (1.0 - Q_topk_ref.sum(-1)) * (-math.log(one_minus_beta))
        ref_jsd = beta * kl_p_m + one_minus_beta * (kl_q_m_topk + kl_q_m_rest)
        (ref_jsd * grad_out).sum().backward()
        ref_grad = ref_logits.grad

        def _fake_all_reduce(tensor, op=None, group=None):
            # Simulate TP=2 all-reduce by summing/maxing across both rank shards
            # (we run both ranks sequentially below using the stored partner tensor).
            return tensor

        # Run both TP ranks and verify against ref_grad slices by simulating all-reduce
        # via a 2-rank lockstep helper.
        for rank in (0, 1):
            local_logits = full_student[:, rank * part_v:(rank + 1) * part_v].clone().requires_grad_(True)
            other_logits = full_student[:, (1 - rank) * part_v:(2 - rank) * part_v].clone()

            # Precompute partner values for all_reduce simulation
            s_max_other = other_logits.max(dim=-1)[0]
            global_max = torch.maximum(full_student[:, :part_v].max(-1)[0], full_student[:, part_v:].max(-1)[0])
            sum_exp_other = torch.exp(other_logits - global_max.unsqueeze(-1)).sum(-1)

            Q_other = torch.exp(other_logits - global_max.unsqueeze(-1)) / (
                torch.exp(full_student[:, :part_v] - global_max.unsqueeze(-1)).sum(-1)
                + torch.exp(full_student[:, part_v:] - global_max.unsqueeze(-1)).sum(-1)
            ).unsqueeze(-1)
            other_start = (1 - rank) * part_v
            other_end = other_start + part_v
            other_mask = (topk_indices >= other_start) & (topk_indices < other_end)
            other_idx = (topk_indices - other_start).clamp(min=0)
            other_idx[~other_mask] = 0
            P_other = torch.where(other_mask, torch.exp(topk_logps), torch.zeros_like(topk_logps))
            logP_other = torch.where(other_mask, topk_logps, torch.zeros_like(topk_logps))
            Q_topk_other = torch.where(
                other_mask,
                Q_other.gather(-1, other_idx),
                torch.zeros_like(topk_logps),
            )
            M_other = beta * P_other + one_minus_beta * Q_topk_other
            kl_pm_other = (P_other * (logP_other - torch.log(M_other + eps))).sum(-1)
            kl_qm_other = (Q_topk_other * (torch.log(Q_topk_other + eps) - torch.log(M_other + eps))).sum(-1)
            q_sum_other = Q_topk_other.sum(-1)

            # Sequence of all_reduce calls in forward + backward:
            # fwd: 1) logits_max (MAX), 2) sum_exp (SUM), 3) Q_topk_sum (SUM), 4) tmp (SUM)
            # bwd: 5) Q_topk_sum (SUM), 6) KL_Q_M_topk_global (SUM)
            reduce_vals = [
                ("max", s_max_other),
                ("sum", sum_exp_other),
                ("sum", q_sum_other),
                ("sum", beta * kl_pm_other + one_minus_beta * kl_qm_other),
                ("sum", q_sum_other),
                ("sum", kl_qm_other),
            ]
            call_idx = {"i": 0}

            def mock_all_reduce(tensor, op=None, group=None):
                kind, partner = reduce_vals[call_idx["i"]]
                call_idx["i"] += 1
                if kind == "max":
                    tensor.copy_(torch.maximum(tensor, partner))
                else:
                    tensor.add_(partner)

            with patch.object(vpkl, "get_tensor_model_parallel_rank", return_value=rank), \
                 patch.object(vpkl, "get_tensor_model_parallel_world_size", return_value=tp_size), \
                 patch.object(vpkl, "get_tensor_model_parallel_group", return_value=None), \
                 patch.object(vpkl.dist, "all_reduce", side_effect=mock_all_reduce):
                jsd = vpkl.VocabParallelTopkJSD.apply(local_logits, topk_logps, topk_indices, beta)
                (jsd * grad_out).sum().backward()

            expected_grad = ref_grad[:, rank * part_v:(rank + 1) * part_v]
            torch.testing.assert_close(local_logits.grad, expected_grad, atol=1e-7, rtol=1e-7)


# ── 2. KLCtx.teacher_field contiguous tail-padding truncation ────────────────

def test_kl_ctx_teacher_field_contiguous_cp1_tp_gt1():
    """KLCtx.teacher_field truncates TP tail padding when cp_partition_mode='contiguous', cp=1, tp>1."""
    with _stub_megatron_modules():
        import coda.backends.megatron.kl_ctx as kl_ctx_mod
        import coda.backends.megatron.cp_utils as cp_utils_mod

        mpu_stub = MagicMock()
        mpu_stub.get_context_parallel_world_size.return_value = 1
        mpu_stub.get_context_parallel_rank.return_value = 0
        mpu_stub.get_tensor_model_parallel_world_size.return_value = 4

        t1 = torch.tensor([1.0, 2.0, 3.0])
        t2 = torch.tensor([4.0, 5.0])
        # sum(total_lengths) = 5, which is not divisible by tp_size=4
        batch = {
            "total_lengths": [3, 2],
            "response_lengths": [2, 1],
            "teacher_log_probs": [t1, t2],
        }
        output_tensor = torch.randn(1, 5, 8)

        with patch.object(kl_ctx_mod, "mpu", mpu_stub), \
             patch.object(cp_utils_mod, "mpu", mpu_stub):
            ctx = kl_ctx_mod.KLCtx(
                batch=batch,
                output_tensor=output_tensor,
                packed_seq_params=None,
                cp_partition_mode="contiguous",
            )
            res = ctx.teacher_field("teacher_log_probs")

        assert len(res) == 2
        torch.testing.assert_close(res[0], t1)
        torch.testing.assert_close(res[1], t2)


# ── 3. TeacherCtx.hidden_states SP detection for short sequences (<= 128) ─────

@pytest.mark.parametrize("use_sp", [True, False])
def test_teacher_ctx_hidden_states_sp_short_seq(use_sp):
    """TeacherCtx.hidden_states detects SP sharding even when sum(total_lengths) <= 128."""
    with _stub_megatron_modules():
        import coda.backends.megatron.kl_ctx as kl_ctx_mod

        mpu_stub = MagicMock()
        mpu_stub.get_tensor_model_parallel_world_size.return_value = 2
        mpu_stub.get_tensor_model_parallel_group.return_value = None
        mpu_stub.get_context_parallel_world_size.return_value = 1

        total_lengths = [30, 40]  # sum = 70 <= 128
        padded_seq_len = 256      # pad_multiplier=128 * tp_size=2
        hidden_dim = 16
        output_tensor = torch.randn(1, padded_seq_len, 8)

        full_hidden = torch.randn(padded_seq_len, 1, hidden_dim)
        if use_sp:
            # SP shard has length 128 > sum(total_lengths)=70, but < output_tensor seq_len=256
            rank0_shard = full_hidden[:128]
            rank1_shard = full_hidden[128:]
            hidden_input = rank0_shard
        else:
            hidden_input = full_hidden

        def fake_all_gather(tensor_list, tensor, group=None):
            tensor_list[0].copy_(rank0_shard.squeeze(1))
            tensor_list[1].copy_(rank1_shard.squeeze(1))

        with patch.object(kl_ctx_mod, "mpu", mpu_stub), \
             patch.object(kl_ctx_mod.dist, "all_gather", side_effect=fake_all_gather) as mock_ag:
            ctx = kl_ctx_mod.TeacherCtx(
                output_tensor=output_tensor,
                total_lengths=total_lengths,
                response_lengths=[10, 15],
                hidden=hidden_input,
                cp_partition_mode="zigzag",
            )
            trajs = ctx.hidden_states()

        if use_sp:
            mock_ag.assert_called_once()
        else:
            mock_ag.assert_not_called()

        assert len(trajs) == 2
        torch.testing.assert_close(trajs[0], full_hidden[:30, 0, :])
        torch.testing.assert_close(trajs[1], full_hidden[30:70, 0, :])


# ── 4. forward_teacher VPP hidden_cache pop only on model[-1] ────────────────

def test_forward_teacher_vpp_only_pops_hidden_on_last_chunk():
    """forward_teacher must only pop hidden_cache when model_chunk is model[-1]."""
    with _stub_megatron_modules():
        import coda.backends.megatron.model as model_mod

        class Chunk0(torch.nn.Module):
            def forward(self, **kwargs):
                return torch.randn(1, 4, 8)

        class Chunk1(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.output_layer = torch.nn.Linear(8, 16)

            def forward(self, **kwargs):
                h = torch.ones(4, 1, 8)
                return self.output_layer(h)

        chunk0 = Chunk0()
        chunk1 = Chunk1()
        model = [chunk0, chunk1]

        policy = MagicMock()
        policy.need_teacher_logits.return_value = True
        policy.collect_teacher.return_value = {}

        batch = {
            "tokens": [torch.tensor([1, 2, 3, 4])],
            "total_lengths": [4],
            "response_lengths": [2],
            "multimodal_train_inputs": None,
        }
        data_iter = MagicMock()
        data_iter.get_next.return_value = batch
        data_iter.image_table = None
        data_iter.micro_batch_indices = [[0]]
        data_iter.rollout_data = {"tokens": [batch["tokens"][0]]}

        config = OmegaConf.create({
            "megatron": {"model": {"cp_partition_mode": "zigzag"}},
            "trainer": {"temperature": 1.0},
        })

        mpu_stub = MagicMock()
        mpu_stub.is_pipeline_last_stage.return_value = True
        mpu_stub.get_context_parallel_world_size.return_value = 1
        mpu_stub.get_tensor_model_parallel_world_size.return_value = 1

        captured_hiddens = []

        def fake_collect_teacher_outputs(*args, hidden=None, **kwargs):
            captured_hiddens.append(hidden)
            return {"teacher_entropy": [torch.zeros(2)]}

        def fake_fb_func(forward_step_func, data_iterator, model, num_microbatches, **kwargs):
            # Simulate VPP: run chunk0 first, then chunk1
            _, loss_fn_0 = forward_step_func(data_iterator[0], model[0])
            loss_fn_0(torch.zeros(1, 4, 16))
            _, loss_fn_1 = forward_step_func(data_iterator[1], model[1])
            loss_fn_1(torch.zeros(1, 4, 16))
            return [{"teacher_entropy": [torch.zeros(2)]}]

        with patch.object(model_mod, "mpu", mpu_stub), \
             patch.object(model_mod, "get_forward_backward_func", return_value=fake_fb_func), \
             patch.object(model_mod, "_get_position_ids", return_value=torch.arange(4).unsqueeze(0)), \
             patch.object(model_mod, "prepare_packed_seq_params", return_value=(torch.arange(4), None)), \
             patch.object(model_mod, "_collect_teacher_outputs", side_effect=fake_collect_teacher_outputs):
            model_mod.forward_teacher(
                config=config,
                policies=[policy],
                model=model,
                data_iterator=[data_iter, data_iter],
                num_microbatches=1,
            )

        assert len(captured_hiddens) == 2
        assert captured_hiddens[0] is None
        assert captured_hiddens[1] is not None
        assert captured_hiddens[1].shape == (4, 1, 8)


# ── 5. get_data_iterator VPP clamp min=microbatch_group_size_per_vp_stage ────

def test_get_data_iterator_vpp_dynamic_batching_min_group_size():
    """When num_microbatches < g, VPP dynamic batching must clamp to min=g (not 1)."""
    with _stub_megatron_modules():
        import coda.backends.megatron.data as data_mod

        config = OmegaConf.create({
            "use_dynamic_batch_size": True,
            "max_tokens_per_gpu": 1000,
        })
        rollout_data = {
            "tokens": [torch.tensor([1, 2, 3, 4])],
            "total_lengths": [4],
        }

        mpu_stub = MagicMock()
        mpu_stub.get_data_parallel_world_size.return_value = 1
        mpu_stub.get_context_parallel_world_size.return_value = 1
        mpu_stub.get_virtual_pipeline_model_parallel_world_size.return_value = 2
        mpu_stub.get_data_parallel_group.return_value = None
        mpu_stub.get_tensor_model_parallel_rank.return_value = 0
        mpu_stub.get_pipeline_model_parallel_rank.return_value = 0
        mpu_stub.get_context_parallel_rank.return_value = 0

        g = 4
        megatron_cfg = SimpleNamespace(microbatch_group_size_per_vp_stage=g)

        with patch.object(data_mod, "mpu", mpu_stub), \
             patch.object(data_mod, "get_model_config", return_value=megatron_cfg), \
             patch.object(data_mod.dist, "all_reduce"), \
             patch.object(data_mod.torch.cuda, "current_device", return_value="cpu"):
            iterators, num_mbs_list = data_mod.get_data_iterator(
                config=config,
                model=[MagicMock(), MagicMock()],  # vpp_size = 2
                rollout_data=rollout_data,
                use_single_mini_batch=True,
            )

        assert num_mbs_list == [g]
        assert num_mbs_list[0] % g == 0
        assert len(iterators) == 2
        assert iterators[0].micro_batch_indices == [[0], [-1], [-1], [-1]]


# ── 6. save_checkpoint always finalizes prior async calls ────────────────────

@pytest.mark.parametrize("async_save", [False, True])
def test_save_checkpoint_always_finalizes_async_calls(async_save):
    """save_checkpoint must finalize pending async saves even when async_save=False."""
    with _stub_megatron_modules():
        import coda.backends.megatron.checkpoint as ckpt_mod

        async_calls_mock = MagicMock()
        optimizer = MagicMock()
        optimizer.sharded_state_dict.return_value = {}
        scheduler = MagicMock()
        scheduler.state_dict.return_value = {}

        with patch.object(ckpt_mod, "async_calls", async_calls_mock), \
             patch.object(ckpt_mod, "unwrap_model", side_effect=lambda m: m), \
             patch.object(ckpt_mod, "_build_sharded_state_dict_metadata", return_value={}), \
             patch.object(ckpt_mod, "_build_model_state_dict", return_value={}), \
             patch.object(ckpt_mod, "_get_rng_state", return_value={}), \
             patch.object(ckpt_mod, "clear_memory"), \
             patch.object(ckpt_mod, "print_memory"), \
             patch.object(ckpt_mod, "_save_dist_checkpointing", return_value=MagicMock()), \
             patch.object(ckpt_mod, "_release_staging_tensors"), \
             patch.object(ckpt_mod.dist, "barrier"), \
             patch.object(ckpt_mod.dist, "get_rank", return_value=0):
            ckpt_mod.save_checkpoint(
                model=MagicMock(),
                optimizer=optimizer,
                scheduler=scheduler,
                ckpt_path="/tmp/fake_ckpt",
                async_save=async_save,
            )

        async_calls_mock.maybe_finalize_async_calls.assert_called_once_with(blocking=True)
