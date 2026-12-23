"""Ascend plugin for SGLang graph capture, GDN and weight updates."""
from functools import cache

from coda.platforms.ascend.runtime import configure_cpu_affinity, configure_hccl_ports


def register():
    import torch

    if hasattr(torch, "npu") and torch.npu.is_available():
        configure_cpu_affinity()
        configure_hccl_ports()
        install_npu_compat()


@cache
def install_decode_state(dtype=None):
    import torch
    from sglang.srt.plugins.hook_registry import HookType, plugin_hook

    backend = "sglang.srt.hardware_backend.npu.attention.ascend_gdn_backend.AscendGDNAttnBackend"

    # Match the BF16 prefill kernel without changing the stored decode state.
    @plugin_hook(f"{backend}.chunk_gdn", type=HookType.AROUND)
    def prefill(chunk, self, q, k, v, g, beta, initial_state, cu_seqlens):
        if q.dtype == torch.bfloat16 and initial_state is not None and initial_state.dtype == torch.float32:
            initial_state = initial_state.bfloat16()
        return chunk(self, q, k, v, g, beta, initial_state, cu_seqlens)

    @plugin_hook(f"{backend}.forward_decode", type=HookType.BEFORE)
    def checked_decode(self, layer, *args, **kwargs):
        if not hasattr(self, "_checked_dtype"):
            state = self.state_layer_cache(layer.layer_id).temporal
            if dtype is not None:
                assert state.dtype == getattr(torch, dtype)
            print("DECODE_DTYPE", state.dtype, flush=True)
            self._checked_dtype = True


@cache
def install_npu_compat():
    """Install Ascend graph capture, GDN and TransferMesh weight loading support."""
    import torch
    from sglang.srt.environ import envs
    from sglang.srt.plugins.hook_registry import HookType, plugin_hook
    from coda.backends.sglang.channel_loader import LOADER_FQN

    # The NPU memory saver's torch hook cannot offload graph pools. Keep native
    # NPU graph capture and only offload weights and KV cache.
    envs.SGLANG_MEMORY_SAVER_CUDA_GRAPH.set(False)
    install_decode_state()

    @plugin_hook(LOADER_FQN, type=HookType.AROUND)
    @torch.no_grad()
    def load_weights(load, model, named_tensors):
        load(model, named_tensors)

        # GDN and KDA cache a contiguous transpose outside the model parameters.
        for layer in model.modules():
            cached = getattr(layer, "_conv_weights_t", None)
            if isinstance(cached, torch.Tensor) and isinstance(getattr(layer, "conv_weights", None), torch.Tensor):
                cached.copy_(layer.conv_weights.T)
