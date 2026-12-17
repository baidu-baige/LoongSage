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

`draft_model_path` is required for eagle/eagle3/standalone/dflash/dspark.
`nextn` may use MTP weights inside the target checkpoint; `ngram` needs no
draft path. `uno` requires `options.uno_lora_path`.

## Draft load format

`conf/default.yaml` defaults to `rollout.sglang_args.load_format: dummy` because
the trainer pushes target weights later. The draft is **not** synced in P1, so
it must load real weights from its checkpoint. The built-in overlay therefore
forces `speculative_draft_load_format: auto` when the target uses `dummy`;
explicit `draft_load_format: dummy`, or `dummy` without a usable draft
checkpoint for draft-loading algorithms (everything except `ngram`), is rejected
at startup.

## PD disaggregation

- Regular mode: speculative decoding is enabled on the regular replica.
- PD mode: `apply_to: auto` selects the decode replica as the speculative
  target. SGLang's EAGLE-family PD handoff requires the same speculative flags
  on prefill to emit draft seed metadata and hidden states, so prefill mirrors
  the built-in coordination flags (never verify/acceleration). Metrics still
  skip prefill. `ngram` needs no draft handoff and stays decode-only; prefill
  strips `speculative_*`.
- `apply_to` can be set explicitly to `regular` or `decode`; `prefill` is not
  a valid target.

## Metrics

The driver collects raw `/get_server_info` and `/metrics` payloads from node-0
engines and reports:

| Metric | Meaning |
| --- | --- |
| `rollout/speculative/accept_length` | Mean accepted tokens per verify step |
| `rollout/speculative/accept_rate` | Draft token acceptance rate |
| `rollout/speculative/verify_count` | Verify-call counter delta |
| `rollout/speculative/accept_length/<worker_type>` | By regular/decode |

`verify_count` uses the `sglang:spec_verify_calls_total` counter delta between
scrapes. `accept_length` and `accept_rate` are weighted by that delta instead of
being averaged blindly across engines. Metrics are sampled at the
rollout/weight-version boundary; failures only log a warning.

## Limitations

- The draft is frozen. Long RL runs can reduce acceptance length as the target
  policy drifts; joint draft training is issue #105.
- R3 (`trainer.use_rollout_routing_replay`) and multimodal are rejected by
  default. Set `speculative.rollout.allow_unverified_combinations: true` only
  after validating their interaction.
- Score Centering requires speculative decoding off.
- QAT emits a warning; verify draft quantization compatibility.
- Per-replica different algorithms are not supported in P1.
