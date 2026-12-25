# Speculative Decoding (Rollout Acceleration, P1)

P1 adds speculative decoding as a built-in **serving-only** rollout feature.
SGLang runs a frozen draft model to accelerate generation; LoongSage does not
train or update that draft. Draft/MTP joint training is tracked separately
(issue #105).

## Enable

Speculative decoding uses SGLang's own `speculative_*` `ServerArgs` fields, set in
`rollout.sglang_args` like any other SGLang argument. SGLang validates them at
startup. With no `speculative_*` field (the default) rollout runs without
speculative decoding.

```yaml
rollout:
  sglang_args:
    speculative_algorithm: EAGLE3   # EAGLE|EAGLE3|NEXTN|STANDALONE|NGRAM|DFLASH|DSPARK|UNO
    speculative_draft_model_path: /path/to/draft
    speculative_num_steps: 3
    speculative_eagle_topk: 1
    speculative_num_draft_tokens: 4   # num_steps + 1 when eagle_topk=1
    speculative_draft_load_format: auto   # required, see "Draft load format"
```

`speculative_*` keys are not in `conf/default.yaml`, so a command-line override
needs `+`, e.g. `+rollout.sglang_args.speculative_algorithm=NEXTN`.

`NEXTN` drafts with the MTP layers inside the target checkpoint and needs no
draft path. EAGLE, EAGLE3 and STANDALONE need `speculative_draft_model_path`.
Other algorithm-specific fields (e.g. `uno_lora_path` for UNO) are also plain
SGLang fields. See `sglang.srt.server_args.ServerArgs` for the full list.

Set `max_running_requests` explicitly. With any speculative algorithm, SGLang
resets an unset `max_running_requests` to 48 per replica, which is far below the
concurrent trajectories of a typical RL step. Size it to the per-replica peak;
larger values also take memory from the KV cache (and, for hybrid
linear-attention models, from the speculative state cache).

## Choosing `speculative_num_steps`

More draft steps raise the acceptance length but make each verify step cost
more, and that cost grows with the number of requests a replica decodes at
once. In a synchronous rollout every request of the step starts together, so
the first part of the step runs at high concurrency and short context, where
extra draft tokens cost more than they save. Longer contexts make verification
cheaper per token, so long agent trajectories gain more from extra steps.

Measured rollout speedup (base rollout time / speculative rollout time − 1),
NEXTN with `speculative_eagle_topk: 1`, 8 × H20, two TP4 replicas:

| Workload | 1 step | 2 steps | 3 steps |
| --- | --- | --- | --- |
| Qwen4-35B-A3B, DAPO 32 × 8, 3 rollout-only steps, one run per setting | +28% (accept 1.81) | +30% (accept 2.27) | +17% (accept 2.44) |
| Qwen3.8-27B, mini-SWE 32 × 8, time until half of the trajectories finished | +10%~+18% | not measured | +12%~+20% |

The SWE ranges come from comparing against two base runs, which differed by 7%
from each other. To pick a value for another model or workload, run a few
`run_mode=rollout-only` steps per setting and compare `timing/rollout` and
`rollout/spec_accept_length`.

## Recipes

| Recipe | Model | Algorithm | Resources |
| --- | --- | --- | --- |
| [qwen3_4b/dapo_spec_h20_1node](../../conf/qwen3_4b/dapo_spec_h20_1node.yaml) | Qwen3-4B, DAPO math | EAGLE3 (separate draft checkpoint) | 1 node × 8 H20 |
| [qwen4_35b_a3b/dapo_spec_h20_1node](../../conf/qwen4_35b_a3b/dapo_spec_h20_1node.yaml) | Qwen4-35B-A3B, DAPO math | NEXTN (MTP layer in the checkpoint) | 1 node × 8 H20 |
| [qwen3.8_27b/swe_spec_h20_1node](../../conf/qwen3.8_27b/swe_spec_h20_1node.yaml) | Qwen3.8-27B, mini-SWE (R2E-Gym) | NEXTN (MTP layer in the checkpoint) | 1 node × 8 H20 |

## Draft load format

Set `speculative_draft_load_format: auto` for every algorithm that has a draft
model (all except `NGRAM`). LoongSage does not set it for you.

`conf/default.yaml` defaults to `rollout.sglang_args.load_format: dummy` because
the trainer pushes target weights later. The draft is **not** synced in P1, so
it must load real weights from its checkpoint. SGLang gives an unset
`speculative_draft_load_format` the target's load format, so without this field
the draft starts with random weights.

## PD disaggregation

`rollout.sglang_args` applies to every replica, and
`rollout.sglang_replicas.<role>.sglang_args` overrides it for one role.

- EAGLE-family algorithms: SGLang's PD handoff needs the same speculative
  flags on prefill (to emit draft seed metadata and hidden states) and on
  decode, so set them in `rollout.sglang_args`.
- `NGRAM` has no draft handoff; set it in
  `rollout.sglang_replicas.decode.sglang_args` only.

## Metrics

SGLang writes per-request speculative counters into `meta_info` when a request
finishes (`spec_verify_ct`, `spec_num_correct_drafts`,
`spec_num_proposed_drafts`). The router adds them up per turn on the
trajectory, and the rollout sampler sums them per step and reports them with the
other `rollout/*` metrics:

| Metric | Meaning |
| --- | --- |
| `rollout/spec_accept_length` | Sum of `completion_tokens` over speculative turns / sum of `spec_verify_ct`: tokens produced per verify step, bonus token included |
| `rollout/spec_accept_rate` | Sum of `spec_num_correct_drafts` / sum of `spec_num_proposed_drafts` |
| `rollout/spec_verify_count` | Total verify steps in the step |

With several data sources, `rollout_per_ds/ds<i>_spec_*` is reported as well.
The metrics are ratios of sums, so long requests weigh by their verify steps.
They do not use SGLang's `/metrics` endpoint and do not need `enable_metrics`.

They cover the same trajectories as the other `rollout/*` metrics: those that
finished and reached the sampler in the step. Aborted requests are not written
to the trajectory and do not count; a partial-rollout trajectory resumed across
steps counts once, in the step it finishes.

## Limitations

- The draft is frozen. Long RL runs can reduce acceptance length as the target
  policy drifts; joint draft training is issue #105.
- Combinations with R3 (`trainer.use_rollout_routing_replay`), multimodal and
  QAT have not been validated.
- Different algorithms on different replicas have not been validated.
