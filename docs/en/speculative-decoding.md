# Speculative Decoding (Rollout Acceleration, P1)

P1 adds speculative decoding as a built-in **serving-only** rollout feature.
SGLang runs a frozen draft model to accelerate generation; LoongSage does not
train or update that draft. Draft/MTP joint training is tracked separately
(issue #105).

## Enable

```yaml
speculative:
  rollout:
    enable: true
    apply_to: auto   # auto|regular|decode; auto = regular, or decode in PD mode
    algorithm: eagle3
    draft_model_path: /path/to/draft
    num_steps: 3
    eagle_topk: 1
    num_draft_tokens: 4
```

Speculative decoding is built into the rollout path; there is no
`rollout.extensions` plugin list. `speculative.rollout.enable: false` (the
default) leaves behavior identical to main.

## Supported algorithms

`algorithm` is lower-case and maps to the SGLang enum:

| Config | SGLang |
| --- | --- |
| `eagle` | `EAGLE` |
| `eagle3` | `EAGLE3` |
| `nextn` | `NEXTN` |
| `standalone` | `STANDALONE` |
| `ngram` | `NGRAM` |
| `dflash` | `DFLASH` |
| `dspark` | `DSPARK` |
| `uno` | `UNO` |

`draft_model_path` is required for eagle/eagle3/standalone/dflash. `dspark`
may omit it when the target checkpoint bundles the draft. `nextn` may use MTP
weights inside the target checkpoint; `ngram` needs no draft path. `uno`
requires `options.uno_lora_path`.

## Draft load format

`conf/default.yaml` defaults to `rollout.sglang_args.load_format: dummy` because
the trainer pushes target weights later. The draft is **not** synced in P1, so
it must load real weights from its checkpoint. `draft_load_format` defaults to
`null`: when the target uses `dummy`, the built-in overlay forces
`speculative_draft_load_format: auto`; otherwise SGLang reuses the target load
format. An explicit `draft_load_format: dummy` is rejected at startup.

## PD disaggregation

- Regular mode: speculative decoding is enabled on the regular replica.
- PD mode: `apply_to: auto` selects the decode replica as the speculative
  target. SGLang's EAGLE-family PD handoff requires the same speculative flags
  on prefill to emit draft seed metadata and hidden states, so the full
  speculative overlay is applied to both prefill and decode. `ngram` needs no
  draft handoff and is applied to decode only.
- `apply_to` can be set explicitly to `regular` or `decode`; `prefill` is not
  a valid target.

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
- Per-replica different algorithms are not supported in P1.
