"""Compatibility for Megatron-Core 0.21 on Ascend 910B."""
import os
from functools import wraps

import torch

from coda.platforms.ascend.runtime import configure_cpu_affinity, configure_hccl_ports


def init_megatron_adaptor():
    # Ray exposes one NPU per worker. Set affinity before the adaptor initializes torch_npu.
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").isdigit():
        configure_cpu_affinity()

    import megatron_adaptor  # noqa: F401

    _install_nvrx_compat()


def install_worker_compat():
    """Run setup in the assigned worker, before it creates process groups."""
    from megatron_adaptor.patches.patch_manager import PatchesManager

    target = "coda.backends.megatron.megatron_train_worker.MegatronTrainWorker.init"
    PatchesManager.register_patch(target, _worker_init_wrapper)
    PatchesManager.get_patch(target).apply_patch()


def _worker_init_wrapper(init):
    @wraps(init)
    def wrapped(self, config, master_addr, master_port):
        setup_worker(config)
        return init(self, config, master_addr, master_port)

    return wrapped


def setup_worker(config):
    configure_hccl_ports()
    # Ray exposes just the assigned physical NPU to each training rank.
    torch.npu.set_device(0)
    model = config.megatron.model
    if model.context_parallel_size > 1:
        # Headwise CP exchanges heads for full sequences before calling the local GDN kernels.
        if getattr(model, "linear_cp_mode", None) not in (None, "headwise"):
            raise ValueError("Ascend GDN requires linear_cp_mode='headwise' when CP > 1")
        model.linear_cp_mode = "headwise"
    install_gdn_kernels(headwise_cp=model.context_parallel_size > 1)

    # transfer_to_npu makes grad.is_cuda true. Keep MCore's dense embedding
    # backward instead of compiling the CUDA Triton token sort on Ascend.
    from megatron.core.fusions import fused_embedding_wgrad

    fused_embedding_wgrad.HAVE_TRITON = False
    if model.pipeline_model_parallel_size > 1:
        # Use native ordered P2P for payloads and skip MCore's post-batch device sync.
        model.batch_p2p_comm = False
        install_pipeline_p2p()


def install_pipeline_p2p():
    """Use Megatron's ordered isend/irecv for variable pipeline shapes on HCCL."""
    from megatron.core.pipeline_parallel import p2p_communication

    # MCore always uses _batched_p2p_ops for shapes, even with batch_p2p_comm=False.
    # Its batched callers wait on a list, while _p2p_ops names the same work handles.
    def exchange(**kwargs):
        return list(p2p_communication._p2p_ops(**kwargs).values())

    p2p_communication._batched_p2p_ops = exchange


def install_gdn_kernels(*, headwise_cp=False):
    """Bind AscendC GDN and MegatronAdaptor's convolution and L2 norm."""
    from fla_npu.ops import ascendc
    from megatron.core.ssm.gated_delta_net import common, gdn
    from megatron_adaptor.patches.megatron import gdn_packed_seq as fallback

    def a2a_cp_to_hp(qkvzba, in_proj_split_sections, cp_size, cp_group, cu_seqlens_q, seq_len, packed_seq_params):
        if cp_size == 1:
            return common.a2a_cp_to_hp(
                qkvzba, in_proj_split_sections, cp_size, cp_group, cu_seqlens_q, seq_len, packed_seq_params
            )

        # Group each projection by destination rank before a single all-to-all.
        # Last-dim index_select would dispatch a slow InplaceIndexAdd in NPU backward.
        sections = qkvzba.split(in_proj_split_sections, dim=-1)
        qkvzba = torch.cat([x.unflatten(-1, (cp_size, -1)) for x in sections], dim=-1).flatten(-2)

        is_thd = packed_seq_params is not None and packed_seq_params.qkv_format == "thd"
        qkvzba = common.tensor_a2a_cp2hp(
            qkvzba, seq_dim=0, head_dim=-1, cp_group=cp_group, undo_attention_load_balancing=not is_thd
        )
        if not is_thd:
            return qkvzba, None
        idx, inv = common._build_thd_cp_a2a_perm(cu_seqlens_q, cp_size, seq_len)
        return qkvzba.index_select(0, idx), inv

    if headwise_cp:
        # GDN imports this helper by name. Leave other MCore attention modules untouched.
        gdn.a2a_cp_to_hp = a2a_cp_to_hp

    class AscendGDN(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v, g, beta, cu_seqlens):
            ctx.params = dict(layout="BSND", scale=k.size(-1) ** -0.5)
            if cu_seqlens is not None:
                # AscendC expects flat (sequence, local chunk) pairs on the host.
                offsets = cu_seqlens.tolist()
                indices = []
                for seq, (start, end) in enumerate(zip(offsets, offsets[1:])):
                    for chunk in range((end - start + 63) // 64):
                        indices.extend((seq, chunk))
                ctx.params.update(cu_seqlens=offsets, chunk_indices=indices)

            out, _, g_cumsum, A, *_ = ascendc.chunk_gated_delta_rule_fwd(q, k, v, g, beta, **ctx.params)
            ctx.save_for_backward(q, k, v, g_cumsum, beta, A)
            return out

        @staticmethod
        def backward(ctx, grad_output):
            dq, dk, dv, dbeta, dg, *_ = ascendc.chunk_gated_delta_rule_bwd(
                *ctx.saved_tensors, grad_output.contiguous(), **ctx.params
            )
            return dq, dk, dv, dg, dbeta, None

    def conv(*args, cp_context=None, **kwargs):
        if cp_context is not None:
            raise NotImplementedError("Ascend GDN does not support chunkwise CP")
        return fallback._npu_causal_conv1d(*args, **kwargs)

    def delta(q, k, v, g, beta, *, cu_seqlens=None, cp_context=None, **kwargs):
        if cp_context is not None:
            raise NotImplementedError("Ascend GDN does not support chunkwise CP")
        # A2 fused backward requires BF16, 128-wide heads and MCore's training defaults.
        if (
            q.dtype != torch.bfloat16 or k.size(-1) != 128 or v.size(-1) != 128
            or kwargs.get("initial_state") is not None or kwargs.get("output_final_state")
            or kwargs.get("use_qk_l2norm_in_kernel") or kwargs.get("head_first")
            or kwargs.get("scale") is not None or kwargs.get("chunk_size", 64) != 64
        ):
            return fallback._npu_chunk_gated_delta_rule(q, k, v, g, beta, cu_seqlens=cu_seqlens, **kwargs)
        return AscendGDN.apply(q, k, v, g, beta, cu_seqlens), None

    # MCore caches the FLA imports before the adaptor registers its replacements.
    # Install all three implementations before enabling the constructor guard.
    for module in (common, gdn):
        module.causal_conv1d = conv
        module.l2norm = fallback._npu_l2norm
        module.chunk_gated_delta_rule = delta
    common.HAVE_FLA = True


def _install_nvrx_compat():
    """Adapt MegatronAdaptor to NVRx 0.6.0 shared-memory checkpoints."""
    from megatron_adaptor.patches.patch_manager import PatchesManager

    writer = "nvidia_resiliency_ext.checkpointing.async_ckpt.filesystem_async.FileSystemWriterAsync"
    # MegatronAdaptor 5a5c154c8 replaces the writer with an unpicklable
    # staticmethod expecting prebuilt buckets. NVRx 0.6 builds them in the worker.
    patch = PatchesManager.get_patch(f"{writer}.preload_tensors")
    if patch is not None and patch.is_applied:
        patch.remove_patch()

    target = f"{writer}.prepare_write_data"
    PatchesManager.register_patch(target, _snapshot_cpu_tensors_wrapper)
    PatchesManager.get_patch(target).apply_patch()


def _snapshot_cpu_tensors_wrapper(prepare_write_data):
    @wraps(prepare_write_data)
    def prepare(self, plan, planner):
        prepare_write_data(self, plan, planner)
        # NVRx already staged device tensors. CPU optimizer state can still
        # alias live tensors that the next training step updates in place.
        if self.use_cpu_shm_for_gpu_tensors and self.uncached_tensor_data is not None:
            _, tensors = self.uncached_tensor_data
            for i, tensor in enumerate(tensors):
                tensors[i] = tensor.detach().clone()

    return prepare
