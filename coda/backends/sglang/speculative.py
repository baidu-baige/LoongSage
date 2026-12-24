"""SGLang speculative decoding rollout support (P1).

Speculative decoding is configured with SGLang's own `speculative_*` ServerArgs
fields in `rollout.sglang_args` or a replica's `sglang_args`, and SGLang
validates them. P1 keeps the draft frozen; draft/MTP joint training is tracked in
#105. Acceptance metrics come from per-request SGLang `meta_info` and are
reduced by the rollout sampler.
"""

from typing import Any


def set_draft_load_format(config: Any) -> None:
    """Load the draft with real weights on replicas whose target loads with dummy.

    The target uses `load_format: dummy` because the trainer pushes its weights
    later. The draft is not synced in P1, and SGLang gives an unset
    `speculative_draft_load_format` the target's load format, so the draft would
    start with random weights. ngram has no draft model.
    """
    # Called after SglangEngine.validate_config merges rollout.sglang_args into every replica.
    for replica_cfg in config.rollout.sglang_replicas.values():
        args = replica_cfg.sglang_args
        algorithm = args.get("speculative_algorithm")
        if (
            algorithm is not None
            and str(algorithm).upper() != "NGRAM"
            and args.get("speculative_draft_load_format") is None
            and args.get("load_format") == "dummy"
        ):
            args.speculative_draft_load_format = "auto"
