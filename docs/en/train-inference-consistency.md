# Train-Inference Consistency

Train-inference inconsistency means that the same trajectory yields different token probabilities under the inference engine (SGLang) and the training engine (Megatron), i.e. `π_rollout ≠ π_train`. The sources of deviation fall into four categories. First, the token sequence used on the training side may itself differ from the one actually generated on the inference side — if a trajectory is returned as text and then re-encoded, the non-invertible tokenizer round-trip causes misaligned token boundaries, and at that point the two sides are no longer comparing the same sequence. Second, the numerical precision of the two sides may not be unified, for example when the inference side enables quantization or a low-precision KV cache while the training side runs bf16. Third, even if the precision is exactly the same, the operator implementations of the two engines are not identical — differences in kernel selection, parallel sharding, and floating-point accumulation order all introduce tiny numerical perturbations. Fourth, these perturbations are amplified by the model architecture — for MoE models, the router's top-k is a discrete decision, so a tiny difference in logits can flip the expert selection and take a completely different compute path, making MoE the worst-hit area for inconsistency. In addition, async and partial rollout scenarios stack weight version differences on top of this. Accumulated deviation invalidates the on-policy assumption and distorts importance ratios, and in severe cases leads to training collapse.

The framework addresses this at three levels:

1. **Source alignment**: TITO whole-chain token passing, R3 routing replay, FP32 LM head, and QAT when the inference side serves a quantized checkpoint directly narrow the gap between `π_train` and `π_rollout`;
2. **Algorithm-level correction**: IS correction / M2PO / OPSM weight or mask out the residual deviation;
3. **Continuous monitoring**: metrics such as `train/is_approx_k3_kl` quantify the deviation between the two engines.

## 1. TITO (Token-In-Token-Out)

The most upstream consistency issue is not probability, but **whether the two sides obtain the same token sequence**.

If trajectories are collected as text, the training side has to re-encode them, and the tokenizer's encode/decode is not strictly invertible (whitespace merging, special tokens being shown or hidden, multi-byte characters being split at token boundaries, and so on), so the re-encoded result may be misaligned with the sequence the engine actually generated; once misaligned, logprobs no longer correspond to tokens, training computes the probability of a different sequence, and in multi-turn settings the error accumulates turn by turn.

By default LoongSage passes only tokens along the whole chain, with no switch required: the Router middleware rewrites the agent's OpenAI chat request into SGLang's native `/generate` and issues it with `input_ids`, always setting `return_logprob=true` (for the DeepSeek-V4 family it additionally forces `skip_special_tokens=false`); on the response side, token ids and logprobs are taken directly from `output_token_logprobs`; multi-turn continuation only incrementally encodes the newly added messages, and the already generated part is never re-encoded; rewrites such as think trimming and length truncation are also performed on the token sequence, with the mask and logprobs sliced in sync.

As a result, the token sequences used by training and inference are exactly the same, and token ↔ logprob ↔ mask are strictly aligned; this is also the precondition for the R3 routing tensors in the next section to be replayed token by token. The cost is that AgentFlow needs to hold a tokenizer consistent with the inference side (provided uniformly by TokenizerManager), while the agent side still faces only the standard OpenAI interface and does not need to be aware of tokens.

## 2. Rollout Routing Replay (R3)

R3 ([arXiv:2510.11370](https://arxiv.org/abs/2510.11370)) targets MoE models: it records the experts actually selected by each MoE layer when the inference engine generates each token, and the training forward pass directly replays the same routing. This eliminates expert selection inconsistency; the replay only fixes the top-k expert selection, and the router weights still participate in gradient computation. It is recommended to enable this by default for RL training of MoE models.

It is enabled with `trainer.use_rollout_routing_replay: true`, after which the whole chain is wired up automatically:

1. SGLang is started with `enable_return_routed_experts`, and every generation returns per-token, per-MoE-layer expert indices along with the response;
2. The Router middleware incrementally collects them turn by turn and concatenates them into the routing tensor for the entire trajectory — operations that rewrite the token sequence, such as multi-turn dialogue, partial rollout continuation, and think block trimming, all maintain this tensor in sync;
3. The training side forces `megatron.model.moe_enable_routing_replay=true`: in the forward-only pass that recomputes `old_log_probs` and in the training forward/backward, the routing tensor is aligned according to CP/TP sharding and then written into the Megatron `RouterReplay` instance of each MoE layer, replacing the router's top-k output.

Notes:

- It is only meaningful for MoE models, and requires SGLang support for returning routed experts (>= 0.5.14);
- If a DP shard contains a trajectory that lacks routing records (for example when recovering from old data), the routing tensor for that whole shard is not passed to the training side (the number of omitted entries is logged at info level), and a training step with R3 enabled then fails because the replay data is unavailable; so make sure every trajectory used for training carries routing records when R3 is on;
- It is compatible with partial rollout: a trajectory continued across weight versions replays the real routing from when each segment was generated; see [bcp_h20_1node.yaml](../../conf/qwen3_30b_a3b/bcp_h20_1node.yaml).

## 3. FP32 LM head

`trainer.use_fp32_lm_head: true` keeps the weights and computation of the output layer (LM head) in FP32 (equivalent to configuring `output_layer` in `megatron.keep_fp32_weights`). Under bf16, the rounding error of the logits enters log_probs directly through softmax, and may become a major source of train-inference probability deviation for dense models; computing the LM head in FP32 can reduce this part of the error, at the cost of extra memory and computation for the output layer.

## 4. Quantization-Aware Training (QAT)

When the inference side serves a quantized checkpoint directly (for example the DeepSeek-V4.1-Flash release weights: FP8 e4m3 with one ue8m0 scale per 32x32 tile for dense layers, MXFP4 for routed experts), the precision gap between bf16 training and quantized inference becomes the main source of train-inference deviation. `trainer.qat: true` makes the training forward see the same numerics as inference:

- **Weights**: after every optimizer step, the weights that the checkpoint stores quantized are overwritten in place with their quantize-then-dequantize values. The fp32 master weights are left untouched and keep accumulating unquantized updates (a straight-through estimator). Weight sync quantizes them again, and the result is bit-identical to the weights the training forward used.
- **Activations**: for the linears the inference side runs as W8A8, the training side fake-quantizes their inputs with SGLang's own quantization kernel (per token, groups of 32 elements, ue8m0 scale), and the gradient passes straight through in the backward pass. Layers whose activations stay bf16 on the inference side (such as the MXFP4 experts) are left as is.

Quantization formats are detected automatically from the safetensors headers of `hf_model_path`; nothing needs to be configured by hand. Whenever the checkpoint is quantized, weight sync and `save_hf` encode back into the original format whether or not QAT is on, and the `save_hf` output can replace the source checkpoint directly. `trainer.qat` only affects the training side.

Usage: point `hf_model_path` directly at the original quantized checkpoint (no bf16 conversion needed); the inference side boots from the same directory. The DeepSeek-V4.1 recipe is [dapo_h20_6node.yaml](../../conf/dsv41_flash/dapo_h20_6node.yaml). The following rollout settings in it are prerequisites for QAT and are validated at startup:

```yaml
rollout:
  env_vars:
    SGLANG_DSV4_FP4_EXPERTS: "1"                        # run routed experts as MXFP4
    SGLANG_SHARED_EXPERT_TP1: "1"                       # keep shared experts unsharded so 32x32 tiles stay whole
    SGLANG_OPT_FP8_WO_A_GEMM: "0"                       # keep wo_a activations in bf16
  sglang_args:
    json_model_override_args: '{"vision_n_layers": 0}'  # boot as a text-only model, otherwise R3 gets no routing
    moe_runner_backend: flashinfer_mxfp4
    flashinfer_mxfp4_moe_precision: bf16                # W4A16 experts; the B200 default is W4A8
    disable_shared_experts_fusion: true                 # run shared experts as dense FP8 linears
trainer:
  qat: true
```

The ERNIE-5.5-Flash release weights are dense FP8 (128x128 tiles, power-of-two scales stored as F32) plus MXFP4 experts; only weight QAT is applied, with no activation fake-quant. The recipe is [ernie55_flash/dapo_h20_6node.yaml](../../conf/ernie55_flash/dapo_h20_6node.yaml); the rollout settings validated at startup:

```yaml
rollout:
  sglang_args:
    moe_runner_backend: flashinfer_mxfp4                # the only backend with in-place MXFP4 weight update and SiTU
    flashinfer_mxfp4_moe_precision: bf16
    disable_shared_experts_fusion: true
```

Notes:

- Enabling `trainer.qat` fails at startup if `hf_model_path` is not a quantized checkpoint;
- So far it has been verified on DeepSeek-V4.1 and ERNIE-5.5-Flash with the SGLang rollout; MTP is not trained and vision is not supported yet;
- With `save_hf` on, every save writes a full checkpoint (including the untrained vision / MTP weights); reserve several hundred GB of disk for the full model;
- Activation alignment covers the quantization function only. The GEMM implementations and accumulation order still differ between the two sides, so the residual deviation is still handled by the algorithm-level correction in Section 5;
- To measure the benefit of QAT, run a control with `trainer.qat: false`: the inference side still serves the quantized weights while the training side does no QAT, then compare `train/is_approx_k3_kl` between the two runs.

## 5. Algorithm-Level Correction

Source alignment cannot fully eliminate the deviation (differences in precision and operator implementation remain), and it does not cover the weight version differences introduced by async / partial rollout; the residual part is handled at the algorithm level, see Section 1.3 of [Training Algorithms](./training-algorithms.md):

- **IS correction**: weights the per-token loss by `π_old / π_rollout`, explicitly folding the residual deviation into the gradient, and clipping or masking when the weight goes out of bounds;
- **M2PO / OPSM**: instead of weighting, they mask out the tokens / sequences with the worst deviation, preventing extreme samples from dominating the update;
- **Score centering**: subtracts the expected score under the inference distribution from the sampled token's score, canceling the drift that train-inference mismatch adds ([arXiv:2609.20807](https://arxiv.org/abs/2609.20807)). When enabled, training requests carry `top_logprobs_num = algorithm.score_centering.topk` (eval requests do not), and the router stores each response token's inference-side top-k ids and log-probs in the trajectory's `rollout_topk_ids` (int32) / `rollout_topk_log_probs` (float32); non-LLM positions such as tool outputs get id `-1` and log-prob `0.0`. The rows are sliced per Segment and shipped to the trainer with the rollout batch.

Another route is `trainer.use_rollout_log_probs: true`: use `π_rollout` directly as the behavior policy in the policy loss, letting the ratio `π_θ / π_rollout` implicitly absorb the train-inference difference and saving the recomputation of `old_log_probs`; this switch is mutually exclusive with IS correction and M2PO.

## 6. Monitoring Metrics

When not in pure-GKD and when the training side has computed `old_log_probs`, the framework always reports the following metrics; among them the clip/nan metrics only appear when IS correction is enabled:

| Metric | Meaning | Interpretation |
| --- | --- | --- |
| `train/is_approx_k3_kl` | The k3 KL estimate between `π_old` and `π_rollout` | A continuous increase means the train-inference deviation is worsening; check the R3 / precision settings (when the inference side serves quantized weights, check that QAT is on), or strengthen the algorithm-level correction |
| `train/is_clip_ratio`, `train/is_nan_ratio` | The fraction of tokens where the IS weight goes out of bounds and the log-ratio is clamped | A high value means the bounds are too tight or the deviation is too large |
| `rollout/partial_ratio`, `rollout/partial_span_max` | The fraction of trajectories spanning weight versions and the maximum span | The degree of off-policyness in async / partial scenarios, see [Fully Async Mode](./fully-async-mode.md) |

With score centering enabled, the following per-token means are also reported. They come from the current training forward (`p`) and the recorded inference top-k `H` (`q`), see [Training Algorithms §1.3](./training-algorithms.md):

| Metric | Meaning | Interpretation |
| --- | --- | --- |
| `train/sc_kl` | `KL(q̂‖p)` between the inference distribution and the current training distribution, exact on the top-k and with the tail modeled as `ρ·p` | The main train-inference mismatch signal under score centering: always ≥ 0 and 0 only when the two match. Unlike `train/is_approx_k3_kl`, it compares against the current `p` rather than `π_old`, uses the whole top-k instead of the sampled token, and is reported even with `trainer.use_rollout_log_probs: true` |
| `train/sc_correction` | The centering term `Σ_{v∈H} c_v·log p_v` subtracted from the sampled token's score, signed | 0 when `p = q`. Read mismatch from `train/sc_kl` |
| `train/sc_rollout_head_mass`, `train/sc_train_head_mass` | Mass of the top-k under `q` and under `p` | Values well below 1 mean the tail model `q_v ≈ ρ·p_v` carries much of the correction; consider a larger `topk` |
| `train/sc_is_weight` | Mean IS weight `f(p_y / q_y)` of the sampled token under the current `p`; only with IS correction | Far from 1 means IS correction reweights the sampled tokens strongly |
| `train/sc_is_clip_ratio` | Fraction of tokens whose sampled IS ratio `p_y / q_y` falls outside `[lower_bound, upper_bound]`; only with IS correction | A high value means the bounds are too tight or the deviation is too large |

In practice, for MoE models the recommended baseline is R3 + IS correction.
