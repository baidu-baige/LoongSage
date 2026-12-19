"""Device-independent SGLang hooks for LoongSage."""
from functools import cache


@cache
def register():
    import torch
    from sglang.srt.plugins.hook_registry import plugin_hook

    # Graph replay uses the captured weight address across channel updates.
    @plugin_hook("sglang.srt.model_loader.loader._initialize_model")
    @torch.no_grad()
    def prepare_lm_head(model, *args, **kwargs):
        processor = getattr(model, "logits_processor", None)
        head = getattr(getattr(model, "lm_head", None), "weight", None)
        if (
            getattr(processor, "use_fp32_lm_head", False)
            and isinstance(head, torch.Tensor)
            and head.dtype in (torch.bfloat16, torch.float16)
            and not getattr(getattr(model, "config", None), "tie_word_embeddings", False)
        ):
            head.data = head.data.float()
