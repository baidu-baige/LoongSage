# Speculative Decoding (Rollout Acceleration, P1)

P1 adds speculative decoding as a **serving-only** rollout extension. SGLang
runs a frozen draft model to accelerate generation; LoongSage does not train or
update that draft. Draft/MTP joint training is tracked separately (issue #105).

## Enable

```yaml
speculative:
  rollout:
    algorithm: eagle3
    draft_model_path: /path/to/draft
    num_steps: 3
    eagle_topk: 1
    num_draft_tokens: 4

rollout:
  extensions: [speculative]
```

`rollout.extensions: []` (the default) leaves behavior identical to main.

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

`draft_model_path` is required for eagle/eagle3/standalone/dflash/dspark.
`nextn` may use MTP weights inside the target checkpoint; `ngram` needs no
draft path. `uno` requires `options.uno_lora_path`.

## Draft load format

`conf/default.yaml` defaults to `rollout.sglang_args.load_format: dummy` because
the trainer pushes target weights later. The draft is **not** synced in P1, so
it must load real weights from its checkpoint. The extension therefore forces
`speculative_draft_load_format: auto` when the target uses `dummy`; a config
with `dummy` and no usable draft checkpoint is rejected at startup.

## PD disaggregation

- Regular mode: speculative decoding is enabled on the regular replica.
- PD mode: speculative decoding is enabled only on decode replicas; prefill
  replicas drop the entire `speculative_*` parameter family.

## Metrics

The driver collects raw `/get_server_info` and `/metrics` payloads from node-0
engines and reports:

| Metric | Meaning |
| --- | --- |
| `rollout/speculative/accept_length` | Mean accepted tokens per verify step |
| `rollout/speculative/accept_rate` | Draft token acceptance rate |
| `rollout/speculative/verify_count` | Verify-call delta |
| `rollout/speculative/draft_count` | Draft-token delta |
| `rollout/speculative/accept_length/<worker_type>` | By regular/decode |

Counters are aggregated by interval delta, not by averaging gauges. Metrics are
sampled at the rollout/weight-version boundary; failures only log a warning.

## Limitations

- The draft is frozen. Long RL runs can reduce acceptance length as the target
  policy drifts; joint draft training is issue #105. The P2 scaffold currently
  raises `NotImplementedError` (it is not usable yet).
- R3 (`trainer.use_rollout_routing_replay`) and multimodal are rejected by
  default. Set `speculative.rollout.allow_unverified_combinations: true` only
  after validating their interaction.
- Score Centering requires speculative decoding off.
- QAT emits a warning; verify draft quantization compatibility.
- Per-replica different algorithms are not supported in P1.
