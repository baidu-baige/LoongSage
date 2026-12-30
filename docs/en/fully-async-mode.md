# Fully Async Mode

Fully async mode deploys rollout (sampling) and training on independent machine resources. Rollout continuously generates trajectories in the background: while the trainer trains the current step, rollout is already producing data for later steps, each time the trainer finishes a step, it takes the next step's data from the completed groups and starts training, waiting when the data is not ready yet. Compared with the default "train the whole batch only after the whole rollout batch completes," this mode overlaps sampling and training, reducing idle time on both types of GPUs. The benefit is especially significant for tasks where sampling and training take comparable time under fully-async and the trainer rarely waits for data.

Note that "fully async" does not mean there is no synchronization boundary at all between training, weight update, and checkpoint saving. At the end of each training step, the system still pauses rollout, cleans up or waits for outstanding requests, decides whether to save a checkpoint based on `trainer.save_freq`, syncs the new weights to the inference engine, and then resumes background production. `stale_steps` sets the maximum number of weight versions a group may span from the first token it generates to the step that trains it, and it also determines the pipeline capacity. It also determines how far rollout can run ahead of training: groups dispatched while the trainer trains step `s` are trained somewhere between step `s+1` and step `s+stale_steps`. <font color="red">**With the default `stale_steps = 0`, no new groups are dispatched during training, so sampling and training do not overlap.**</font> **The scheduler guarantees that every trajectory's span (the weight version at training minus the weight version of its first token) is at most `stale_steps`.** The larger this value, the more off-policy the trajectories can potentially be. Since the weights used by rollout and training may differ, it is recommended to combine with off-policy protection mechanisms such as IS correction, M2PO, or OPSM.

It is recommended to use [conf/qwen3_30b_a3b/dapo_h20_1node.yaml](../../conf/qwen3_30b_a3b/dapo_h20_1node.yaml) as the starting configuration. Before running, replace `hf_model_path`, `prompt_data_path`, `checkpoint_path`, the tracking address, and the GPU topology inside, and switch `colocate` to `false` (that example is colocated by default):

```bash
python -m coda.controller.trainer --config-name qwen3_30b_a3b/dapo_h20_1node \
  colocate=false fully_async.enable=true
```

For a complete, runnable 2-node fully-async recipe (one training node + one rollout node), see [qwen4_35b_a3b/swe_fully_async_h20_2node](../../conf/qwen4_35b_a3b/swe_fully_async_h20_2node.yaml).

## 1. Key Parameters

The table below summarizes the fully-async switch, parameters directly involved in async scheduling, and related parameters that affect step-boundary cleanup behavior. The following symbols are used throughout: `B_i` denotes `data_sources[i].num_prompts_per_step`, `N_i` denotes `data_sources[i].num_trajectories_per_prompt` (for a single data source, written `B` and `N`), and `M` denotes `trainer.mini_batch_size`.

| Parameter | Default | Description | Constraints or Recommendations |
| --- | ---: | --- | --- |
| `fully_async.enable` | `false` | Whether to enable the fully-async training pipeline. Once enabled, a background rollout producer, collector, and the `StalenessGuard` scheduler are created. | Must be used together with `colocate: false`. |
| `fully_async.sliding_window` | `no-window` | Controls prompt group dispatch and collection strategy. Options: `no-window`, `window-gated`, `windowed-fifo`. | See Section 3 for how to choose. |
| `fully_async.stale_steps` | `0` | Span bound in weight versions (weights update once per training step); it also determines the pipeline capacity. All three built-in strategies use this value. | <font color="red">**Must be an integer `>= 0`**</font>; validated at startup, a fractional value raises an error. |
| `colocate` | `true` | Whether rollout and trainer share the same GPU pool. | Must be set to `false` for fully-async, so the cluster needs to host both trainer GPUs and rollout GPUs. |
| `run_mode` | `default` | Entry mode. | Fully-async only supports `default`; `train-only` and `rollout-only` are not supported. |
| `data_sources` | `[${data_source}]` | The list of data sources actually used. | Supports multiple data sources (each with its own agent/reward/sandbox config); each source maintains its own `StalenessGuard` and window policy (`capacity = B_i * (1 + stale_steps)`) and contributes `B_i = data_sources[i].num_prompts_per_step` groups per step. |
| `data_source.num_prompts_per_step` | `64` | The number of prompt groups `B_i` planned to be consumed per training step from each data source, and also the base batch size of its sliding window. Each group contains `N_i` trajectories. | Total trajectories across all data sources (`sum(B_i × N_i)`) must be divisible by `M` (for a single source, `(B × N) % M == 0`), otherwise an error is raised. |
| `trainer.mini_batch_size` | `64` | Trajectories per optimizer step. Each step the trainer fetches `B_i` groups from each data source's `StalenessGuard` and issues one training call; the worker splits the combined trajectories into `sum(B_i × N_i) / M` mini-batches, exactly as in synchronous mode. | `sum(B_i × N_i) % M == 0` (validated at startup). |
| `trainer.num_nodes`, `trainer.num_gpus_per_node` | `1`, `8` | Defines the resident training GPU pool. | The total training GPU count is their product and is not shared with rollout. |
| `rollout.num_gpus_per_node`, `rollout.sglang_replicas.*` | See default config | Defines the resident SGLang GPU pool, the number of replicas, and the GPU count per replica. | Total rollout GPU count is the sum of `num_nodes × rollout.num_gpus_per_node` for each replica type. |
| `rollout.sampler.num_oversample` | `0` | Additional dispatch amount used by synchronous dynamic sampling. | Must be `0` in fully-async; additional in-flight capacity is uniformly controlled by `stale_steps`. |
| `rollout.partial` | `false` | Whether to abort in-progress requests at the step boundary. When set to `true`, requests are cancelled and complete groups are put back into the datasource buffer; when set to `false`, all in-flight requests are waited on before recycling. | For long trajectories or multi-turn agents, `true` is generally recommended to reduce pipeline bubbles caused by long-tail trajectories. |
| `rollout.mask_offpolicy_in_partial_rollout` | `false` | When restoring a partial trajectory, set the `loss_mask` to 0 for response tokens already generated by older versions. | Can only be enabled when `rollout.partial: true`. |
| `rollout.sglang_args.max_running_requests`, `agentflow.router.max_connections` | The latter is `512` | Limits the concurrency of the inference service and the Router respectively. | These are performance tuning options, to be configured together with the maximum trajectory scale of `B × N` and the number of multi-turn requests per trajectory. |
| `algorithm.m2po.*` | Off by default | Filters tokens with the largest bias based on the second moment of `old_log_probs - rollout_log_probs`. | Cannot be used together with `trainer.use_rollout_log_probs: true`. |
| `algorithm.opsm.*` | Off by default | When advantage is negative and sequence KL exceeds a threshold, masks out the gradient for that sequence. | Can be combined with other off-policy protection mechanisms; the example configuration above only enables IS correction, so M2PO and OPSM have to be turned on as needed. |

The capacity semantics of `fully_async.stale_steps` are as follows:

```text
capacity = B * (1 + stale_steps)
```

For example, when `B=64` and `stale_steps=1`, the capacity is 128 prompt groups, covering up to about 2 training steps worth of prompts. The number of trajectories per group is still determined by `N`. Increasing this parameter typically improves pipeline fill rate, but also increases the risk of policy staleness.

Capacity only limits the number of groups. The span bound is guaranteed separately by `StalenessGuard`, as described in Section 2.1.

**Keep `NCCL_CUMEM_ENABLE` the same on both sides when training and rollout share a node**: if training GPUs and rollout GPUs are on the same node, weight sync between the two kinds of processes goes over intra-node NCCL P2P. If their `NCCL_CUMEM_ENABLE` values differ, the initial weight sync fails with `Cuda failure 'invalid argument'`. By default they do differ: SGLang sets the variable to `0` when it is unset, while the training processes use the NCCL default (on). Either `trainer.env_vars.NCCL_CUMEM_ENABLE: "0"` or `rollout.env_vars.NCCL_CUMEM_ENABLE: "1"` works. With `enable_symm_mem` on, SGLang forces it to `1`, so only the latter works. When training and rollout are on different nodes, weight sync goes over IB and nothing needs to be set.

## 2. Principles

Fully-async mode consists of three concurrent entities:

1. **rollout producer**: Runs in an independent thread and its event loop, reads prompt groups from the datasource, and dispatches them to AgentFlow according to the sliding window strategy. AgentFlow then interfaces with the inference engine.
2. **collector**: Runs in another background thread. When each terminal trajectory completes (success, failure, or cancellation), it first enters `TrajQueue`; the collector waits for `N` trajectories of the same prompt to be assembled, then after strategy checks, performs filtering and statistics, and finally hands the valid complete group to `StalenessGuard`, marking it ready. Filtered-out groups are removed from `StalenessGuard`.
3. **trainer consumer**: Runs in the main thread. Each step it fetches `B` ready groups from `StalenessGuard`, assembles them into training data, and issues one training call; the worker performs `(B × N) / M` optimizer updates on it. After training (even if training raises), it tells `StalenessGuard` that these groups have been trained, freeing their slots.

`TrajQueue` and `StalenessGuard` decouple "trajectory completion" from "training consumption":

- `TrajQueue`: AgentFlow → collector. Aggregates single trajectories by `prompt_id`; a group can only be dequeued once fully assembled.
- `StalenessGuard`: records each dispatched group's state (generating, ready, pulled and waiting for training), dispatch sequence number (increased by 1 for each newly dispatched group) and train-by version (see Section 2.1), stores the ready `TrajectoryGroup`s, and decides the dispatch budget and which groups each step takes. All state is protected by one lock.

![Fully async mode architecture](../_static/image/fully-async-architecture.svg)

The synchronization relationships within a single training step are as follows:

1. The producer and collector run continuously; the trainer waits until `B` completed groups are available, fetches them, and trains once on the whole step (`(B × N) / M` optimizer updates inside the worker).
2. After training, the trainer calls `pause()`. Exactly `B × N` trajectories have been consumed at this point. The producer stops dispatching new requests and, based on `rollout.partial`, either cancels or waits for unfinished requests; ready groups stay in `StalenessGuard` and can be used in the next step. Groups with all `N` trajectories are put back into the datasource buffer and keep their sequence number and train-by version in `StalenessGuard`; groups that are not complete are dropped and removed from `StalenessGuard`.
3. Once cleanup finishes, the system aggregates rollout metrics for this step, decides whether to save a checkpoint based on `trainer.save_freq` (when saving, ready prompts not yet trained are additionally recorded so that they can be regenerated after recovery; on restore they are counted in `StalenessGuard` again), and syncs the latest model weights. SGLang flushes the prefix/KV cache corresponding to the old weights before the update.
4. `resume()` increments the rollout step by one; the newly synced weights are also exposed to SGLang with an incremented `weight_version`, and the producer resumes production afterwards. The version returned by SGLang is recorded in the version fields of each generated token as well as the start/end fields of the trajectory, used for monitoring and off-policy correction.

On the training side, `old_log_probs` is computed once for the whole step before any optimizer update, so the live actor weights at that point are exactly the policy last pushed to rollout; no separate old-policy snapshot is needed. The cost is that all `B` groups of the step must be ready before training starts, so an already-ready part cannot be trained first. The overlap across steps is unaffected: while the trainer trains step `s`, rollout still produces data for later steps.

### 2.1. How the Span Bound Is Guaranteed

`StalenessGuard` gives every group a train-by version:

```text
train_by = weight version of the first token + stale_steps
```

Until a group generates its first token, the current weight version stands in for the first-token version, and it is updated at the start of each new step. A group must be trained at or before its `train_by` step, so its span stays within `stale_steps`.

So that every group can be trained on time, `StalenessGuard` maintains the following condition:

```text
for every o = 0, 1, ..., stale_steps:
    untrained groups with train_by <= current version + o  <=  training slots left in this step + o × B
```

"Untrained groups" covers both generating and ready groups. Each step has `B` training slots.

- **Dispatch**: every newly dispatched group gets train-by "current version + `stale_steps`", so it is counted only in the `o = stale_steps` term; the groups counted by the other terms do not change. Therefore, dispatching the smaller of what the policy asks for and `training slots left in this step + stale_steps × B − untrained groups` keeps the condition satisfied.
- **Taking a batch**: the trainer picks `B` ready groups ordered by `train_by` (ties broken by dataset order) and checks, term by term, that the groups left behind still satisfy the condition. If not, the trainer keeps waiting until the group with the earliest train-by is ready. A slow group with an early train-by version therefore cannot be passed over indefinitely by later groups.
- **Groups put back at the step boundary**: they keep their original sequence number and train-by version when re-dispatched, so the span is still measured from the earliest token they generated.

If a group never becomes ready, the trainer raises `TimeoutError` after `rollout.sampler.timeout`; if the condition can no longer hold (for example, a group's train-by version has passed), it raises `StalenessInfeasible`. Neither path hands data exceeding the span bound to training.

## 3. Sliding Window Strategies

All three strategies count in prompt groups. Let:

- `R`: number of groups already dispatched but not yet collected by the collector;
- `Q`: number of ready groups not yet taken by the trainer;
- `P`: number of groups taken by the trainer but not yet trained;
- `C = B × (1 + stale_steps)`.

A policy only decides "how much to dispatch" and "which completed groups may be collected". **The final dispatch count still goes through the train-by check of Section 2.1, so all three strategies have a span bound of `stale_steps`.**

| Strategy | Dispatch Constraint | Collection Constraint | Main Trade-off |
| --- | --- | --- | --- |
| `no-window` | `R + Q + P <= C` | Any completed group | Throughput-first, largest deviation in completion order |
| `window-gated` | `R + Q + P <= C`, and the next dispatch sequence number minus the oldest uncollected sequence number is less than `C` | Any completed group | Limits how far slow samples can be crossed at the source |
| `windowed-fifo` | `R + Q + P <= C` | Only collects the first `B` sequence numbers starting from the current oldest uncompleted sequence number | Aggressive dispatch, but training sample order is closer to FIFO |

Beyond the three built-in strategies, you can register your own — see the [Custom Sliding Window Strategy Development Guide](./custom-sliding-window.md).

### 3.1. no-window

`no-window` only controls total capacity:

```text
dispatch_count = max(0, C - R - Q - P)
```

Any complete group that finishes first can be collected. Therefore, slow requests do not block subsequent prompts, and this usually achieves the highest GPU utilization; however, training data will be more biased towards easy-to-complete or shorter samples, and it has the weakest preservation of the original data order.

Applicable scenarios: throughput-first tasks, tasks with fairly uniform lengths, tasks insensitive to data order, or tasks with strong off-policy corrections already enabled. Under this strategy, `stale_steps` directly represents the additional global in-flight/buffer capacity.

### 3.2. window-gated

`window-gated` assigns a monotonically increasing sequence number to each dispatched group, and imposes both of the following constraints:

```text
next_seq - oldest_uncollected_seq < C
R + Q + P <= C
```

`next_seq` is the sequence number the next new group will get, and `oldest_uncollected_seq` is the sequence number of the oldest uncollected group.

If the earliest prompt in the window takes a long time to complete, even if subsequent prompts have completed and been consumed, new prompts cannot be continuously dispatched. Only after the earliest uncompleted sequence number moves forward can the window continue to slide; on the collection side, any completed group within the window is still allowed to be collected.

Applicable scenarios: cases that need to limit the maximum distance by which a request can be crossed by subsequent data, reducing sampling bias caused by variance in completion time, while still allowing out-of-order completion within the window. The cost is that a single extremely slow group can reduce rollout utilization. Under this strategy, `stale_steps` directly enlarges the window between "earliest uncompleted sequence number" and "next-to-dispatch sequence number". The window `C` equals the capacity, and `R + Q + P <= C` already limits the number of in-flight groups, so the window only bites when many groups after the oldest uncollected one have been collected and trained.

### 3.3. windowed-fifo

`windowed-fifo` has the same dispatch capacity as `no-window`, i.e., `R + Q + P <= C`; the difference lies on the collection side. Suppose the current earliest uncompleted sequence number is `min_seq` and a complete group's sequence number is `seq`; only groups satisfying the following can be collected from `TrajQueue`:

```text
seq - min_seq < B
```

Therefore, this strategy is not strictly item-by-item FIFO, but rather **uses one training step's prompt count `B` as the collection window**: out-of-order completion is still allowed inside the window; groups outside the window remain in `TrajQueue` even if they finish first, until the front of the window slides forward.

Applicable scenarios: cases where the training order should be closer to the original dataset order, or that want to reduce bias introduced by short samples entering training first, while not wanting to restrict subsequent request dispatch as strictly as `window-gated`. `stale_steps` only enlarges the total dispatch capacity `C`; the collection window is always `B` and does not change with `stale_steps`. Note that completed groups outside the window stay in `TrajQueue`, still count against `R` and total capacity, occupy queue memory, and may cause head-of-line blocking.

## 4. Statistics and Metrics

Fully-async mode reports the following new or noteworthy metrics after `pause()` completes at each step:

| Metric | Meaning | Interpretation |
| --- | --- | --- |
| `rollout/ready_groups` | Number of ready prompt groups in `StalenessGuard` not yet taken by the trainer, measured at the moment step-boundary cleanup finishes. | If this stays at 0 for a long time while `timing/rollout` is high, the trainer is frequently waiting for data; if it remains large, rollout production is ahead and memory usage may rise. |
| `rollout/staleness_max`, `rollout/staleness_mean` | Maximum and mean of `current step − start_rollout_weight_version` (the trajectory's first-token weight version) over the trajectories trained in this step. | The maximum should not exceed `stale_steps`. |
| `rollout/staleness_over_limit` | Fraction of those trajectories whose span exceeds `stale_steps`. | Normally 0. |
| `rollout/staleness_missing_version` | Number of trajectories with no recorded first-token version (version `-1`); they are excluded from the three metrics above. | If it stays non-zero, check that SGLang returns `weight_version`. |
| `rollout/filter_drop` | Number of prompt groups dropped by the collector via `rollout.filter` during this step (unified across synchronous dynamic sampling and fully-async). | If persistently high, check reward/status filter conditions and data quality. |
| `rollout/partial_ratio` | The proportion of trajectories consumed by the trainer in this step whose first and last generated responses use different `weight_version`. | Measures whether a single trajectory crosses a weight update boundary; a value of 0 does not equate to fully on-policy, only that the start/end versions did not change. |
| `rollout/partial_span_max` | The maximum value of `end_rollout_weight_version - start_rollout_weight_version` among consumed trajectories in this step. | Greater than 1 means at least one trajectory crossed multiple weight versions; partial recovery and off-policy correction should be examined. |
| `rollout/partial_restored_count` | The number of trajectories put back into the datasource buffer that belong to complete prompt groups during step cleanup; only reported when there is data to recycle. | "Complete" means `N` trajectories of the same prompt have been assembled, not that each trajectory has finished generating. This value divided by `N` is the number of restored groups. |
| `rollout/partial_dropped_incomplete_count` | The number of trajectories dropped during step cleanup because `N` had not been assembled and could not be recovered; only reported when there is data to recycle. | A high value means step boundaries frequently interrupt partial trajectories of the same prompt. |
| `timing/pause_delay` | Total time spent after the trainer issues pause, waiting for the producer to cancel or await requests, clear `TrajQueue`, and put complete groups back into the datasource. | When `rollout.partial: false`, this metric also includes the time waiting for all in-flight requests to complete, which can be large. |
| `perf/wait_ratio` | Fraction of `wait + timing/train` the trainer spent **not training**, i.e. `wait / (wait + timing/train)`. Here `wait` is accumulated outside the training block via an `inverse_timer` (data fetch, trajectory processing, teacher, pause, etc.); it is used only to derive this ratio and is not reported on its own. | Higher values mean the trainer is frequently starved by rollout production; consider raising rollout concurrency or relaxing staleness. |

Additionally, in fully-async mode, `timing/rollout`, `timing/process_traj`, `timing/teacher` (if enabled), `timing/train`, `timing/step`, `timing/save_ckpt`, and `timing/update_weights` are all recorded once per step.

Compared with colocate/synchronous mode, the following metrics differ in how they are computed or in what they mean:

- `rollout/partial_ratio` and `rollout/partial_span_max`: in synchronous mode they are computed over the currently accepted groups of the whole batch; in fully-async mode they are computed over the trajectories actually taken from `StalenessGuard` for this step.
- Training metrics such as `train/loss`, `train/pg_loss`, `train/entropy`, `train/grad_norm`, `train/approx_kl`, `train/clip_ratio`, `train/dual_clip_ratio`, `train/nan_ratio`, and `train/is_*`: fully-async mode trains once per step, so these are reported exactly as in synchronous/colocate mode (averaged over the step's mini-batches inside the worker).
- `timing/rollout`: in fully-async mode, this metric mainly represents the wall-clock time the trainer spends waiting for `StalenessGuard` to assemble a trainable batch and taking it, not the time for the background inference engine to complete a whole batch of generation. When the group with the earliest train-by version is not ready yet, the trainer keeps waiting for it, so long-tail groups show up directly in this metric. Analyze it together with `rollout/ready_groups` and `timing/pause_delay`.
- Fully-async mode does not execute the `offload_rollout`, `onload_train`, `offload_train`, `onload_rollout_weights`, and `onload_rollout_kv` stages of colocate mode, so the corresponding timing metrics are not produced. Fully-async mode keeps models resident on independent GPUs and directly updates the rollout weights at the step boundary.

## 5. Experimental Results

### 5.1. dapo-math (Long-Response Math Task)

#### 5.1.1. Experimental Setup

In this section, `stale_steps` only limits the pipeline capacity `int(B × (1 + stale_steps))`; <font color="red">**it does not limit how many weight versions a trajectory actually spans**</font>. The "ready groups" column is the number of groups that have finished generating but have not yet been taken by the trainer; "cross-version trajectory ratio" is the share of trajectories whose first and last generated tokens use different weight versions; "trajectories restored at step boundary" is the number of trajectories that were interrupted at the end of a step, belong to complete groups, and were put back into the datasource to continue generating. All three columns take the value of the last step.

* Machine: 2 × H20 (16 GPUs total)
* Model: Qwen3-30B-A3B (bf16, TP=4, PP=2, EP=4)
* Algorithm: GRPO + IS correction + M2PO + OPSM
* Dataset: dapo-math-17K
* Rollout length: `max_response_length = 20K` tokens
* Engine: SGLang + Megatron
* `num_prompts_per_step = 64`, `num_trajectories_per_prompt = 8`, `mini_batch_size = 128`
* Total steps: 100

**Resource allocation**:

* `colocate` mode: all 16 GPUs simultaneously host both trainer and rollout.
* `fully_async` mode: `trainer.num_nodes = 1` (8 GPUs) + `rollout.sglang_replicas.regular.num_nodes = 1` (8 GPUs, `num_gpus_per_replica = 4`, 2 replicas in total).

All fully-async experiments set `rollout.partial = true` and `rollout.mask_offpolicy_in_partial_rollout = true`. Because step 0 additionally needs to complete the first-round prefix cache warmup on the SGLang side, KV cache initialization, and the initial fill of the fully-async buffer, its cost is significantly higher than steady state; therefore, below we report both the full 100-step and the 99-step (excluding step 0) speedup numbers (the excluding-step-0 basis is called the steady-state basis below).

#### 5.1.2. Fully-async vs. colocate

| config | resource | avg step (100 steps) | speedup | avg step (excl. step 0) | speedup (excl. step 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|
| colocate | 16 | 580.79 | 1.00x | 578.63 | 1.00x |
| colocate + partial | 16 | 489.63 | 1.19x | 486.34 | 1.19x |
| fully_async (no-window, stale_steps = 1) | 8:8 | 454.50 | 1.28x | 451.74 | 1.28x |
| fully_async (windowed-fifo, stale_steps = 1) | 8:8 | 434.76 | 1.34x | 424.30 | 1.36x |
| fully_async (windowed-fifo, stale_steps = 2) | 8:8 | 428.76 | 1.36x | 414.58 | 1.40x |

Under the best configuration (`windowed-fifo`, `stale_steps = 2`), the end-to-end 100-step average per-step time drops from 580.79s to 428.76s (1.36x); excluding the cold-start overhead of the first step, the steady-state speedup reaches 1.40x. Compared with the colocate baseline that also enables partial rollout, the steady-state average per-step time is reduced by about 15%.

#### 5.1.3. Sliding Window Strategy Ablation

Fixing `stale_steps = 1`, 8:8 resource allocation, and `rollout.partial = true`, we switch `sliding_window` and align the comparison with colocate:

|         config          | avg step (100) | speedup | avg step (excl. step 0) | speedup (excl. step 0) | ready groups | cross-version trajectory ratio | trajectories restored at step boundary |
|:-----------------------:|:--------------:|:-------:|:-----------------------:|:----------------------:|:-----------------:|:-------------:|:------------------------:|
|   colocate (baseline)   |     580.79     |  1.00x  |          578.63         |          1.00x         |         -         |     0.000     |             -            |
|      no-window          |     454.50     |  1.28x  |          451.74         |          1.28x         |         27        |     0.834     |            808           |
|     windowed-fifo       |     434.76     |  1.34x  |          424.30         |          1.36x         |         13        |     0.852     |            920           |

* Both sliding window strategies achieve 1.28x–1.36x speedup relative to colocate; `windowed-fifo` takes about 4.3% (100-step basis) to 6.1% (excluding step 0) less time per step than `no-window`.
* `windowed-fifo` has significantly fewer ready groups not yet taken by the trainer (13 vs. 27): the collection window constraint keeps completed but later-sequence groups in `TrajQueue`, so trainer consumption and rollout production are more in sync; `no-window` allows fast samples to enqueue without limit, so the buffer is more easily filled with early-completing short samples.
* The two have a similar scale of partial recovery: the cross-version trajectory ratio is 0.834 and 0.852, and the number of trajectories restored at the step boundary is 808 and 920.
* On dapo-math, `windowed-fifo` is recommended (the configured default of `fully_async.sliding_window` is still `no-window`); `no-window` fits tasks with fairly uniform sample lengths, insensitivity to sampling order, or with strong off-policy corrections already enabled.

#### 5.1.4. stale_steps Ablation

Fixing `sliding_window = windowed-fifo`, 8:8 resource allocation, and `rollout.partial = true`, we sweep `stale_steps` and align with colocate:

|      config       | pipeline capacity `int(B × (1 + stale_steps))` | avg step (100) | speedup | avg step (excl. step 0) | speedup (excl. step 0) | ready groups | trajectories restored at step boundary |
|:-----------------:|:----------------------------------------:|:--------------:|:-------:|:-----------------------:|:----------------------:|:-----------------:|:------------------------:|
| colocate (baseline) |                     -                  |     580.79     |  1.00x  |          578.63         |          1.00x         |         -         |             -            |
|   stale_steps = 1 |                    128                   |     434.76     |  1.34x  |          424.30         |          1.36x         |         13        |            920           |
|   stale_steps = 2 |                    192                   |     428.76     |  1.36x  |          414.58         |          1.40x         |         18        |           1392           |

* Raising `stale_steps` from 1 to 2 improves the steady-state (excluding step 0) speedup from 1.36x to 1.40x, and the steady-state avg step from 424.30s to 414.58s, a reduction of about 2.3%. The overall gain relative to colocate mainly comes from "generation and training overlap"; `stale_steps` mainly provides additional buffer depth to absorb rollout jitter.
* The speedup gain on the 100-step basis (1.34x → 1.36x) is smaller than on the steady-state basis (1.36x → 1.40x): a deeper buffer takes longer to fill, and the step 0 cost of `stale_steps = 2` is as high as 1832.71s, significantly higher than 1470.11s for `stale_steps = 1`, offsetting the steady-state gain of subsequent steps. The more training steps there are, the closer the end-to-end speedup will be to the steady-state number.
* The number of trajectories restored at the step boundary rises from 920 to 1392, indicating that a wider staleness lets more trajectories cross weight updates during recovery. The corresponding off-policy bias must be controlled through the partial loss mask (`rollout.mask_offpolicy_in_partial_rollout`) along with the combination of IS correction / M2PO / OPSM; blindly enlarging it in the absence of these protection mechanisms is not recommended.

**Summary: on dapo-math, fully-async is 1.28x–1.36x faster than colocate without partial (1.28x–1.40x excluding the first step), and its steady-state per-step time is another 7%–15% lower than colocate with partial; when only capacity is limited and the weight-version span is not, raising `stale_steps` from 1 to 2 with `windowed-fifo` cuts the steady-state step time by about 2.3% (424.30s→414.58s), but step 0 grows from 1470.11s to 1832.71s.**

### 5.2. mini-swe (Multi-Turn Agent Task)

These measurements were taken with a scheduler that limits both the pipeline capacity and how many weight versions a trajectory actually spans.

#### 5.2.1. Experimental Setup

* Machine: 2 × H20 (16 GPUs total)
* Model: Qwen4-35B-A3B (bf16)
* Dataset: R2E-Gym (mini-swe multi-turn agent with sandboxes)
* Engine: SGLang + Megatron
* `num_prompts_per_step = 32`, `num_trajectories_per_prompt = 8`
* Total steps: 40
* `rollout.sampler.num_oversample = 0`
* All runs set `rollout.partial = true` and `rollout.mask_offpolicy_in_partial_rollout = true`, and do not save checkpoints (`trainer.save_freq = -1`)

**Resource allocation**:

* `colocate` mode: `trainer.num_nodes = 2`; all 16 GPUs simultaneously host both trainer and rollout.
* `fully_async` mode: `trainer.num_nodes = 1` (8 GPUs) + one rollout node (8 GPUs).

All three fully-async runs set `fully_async.stale_steps = 2`, with `fully_async.sliding_window` set to `no-window`, `window-gated`, and `windowed-fifo` respectively.

#### 5.2.2. Fully-async vs. colocate

| run | resource | avg step (40 steps) | speedup | avg step (excl. step 1) | speedup (excl. step 1) | rollout / wait | train | total | reward |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| colocate | 16 | 1859.6 | 1.00x | 1849.1 | 1.00x | 1417.9 | 395.0 | 20.66 h | 0.720 |
| fully_async (no-window, stale_steps = 2) | 8:8 | 1014.2 | 1.83x | 996.8 | 1.86x | 176.0 | 784.3 | 11.27 h | 0.719 |
| fully_async (window-gated, stale_steps = 2) | 8:8 | 948.8 | 1.96x | 930.3 | 1.99x | 133.3 | 762.2 | 10.54 h | 0.729 |
| fully_async (windowed-fifo, stale_steps = 2) | 8:8 | 922.2 | 2.02x | 892.0 | 2.07x | 101.6 | 767.9 | 10.25 h | 0.711 |

(Times in seconds. `rollout / wait`: for fully-async, the `timing/rollout` the trainer spends waiting for and taking a batch of groups; for colocate, the `timing/rollout` of the whole-step rollout. `reward` is the mean of `rollout/reward_mean` over 40 steps.)

* **The three fully-async runs are 1.83x–2.02x faster than the same-config colocate run** (1.86x–2.07x excluding step 1). Among the three, `windowed-fifo` has the shortest average step (922.2s) and `no-window` the longest (1014.2s). The gap mainly comes from a few long-tail steps: a group's trajectory takes too long, the group is not ready by its train-by version, and the trainer has to stop and wait for it (see Section 2.1). `no-window` has two steps that waited 1851s and 3087s, `window-gated` one step that waited 3332s, and, apart from step 1, the longest wait in `windowed-fifo` is 867s. On the other 32 steps without long waits, the three runs average 863.4s, 840.7s, and 831.3s per step, within 4% of each other. All three policies pick groups by train-by version when taking a batch, which step a long-tail group lands on is decided by sampling, and each policy was run only once, so <font color="red">**this ordering should not be read as a fixed difference between the policies**</font>.
* Of colocate's 1859.6s per step, 1417.9s is spent waiting for rollout: each step waits for the slowest of the 32 groups. The fully-async runs cut that wait to 102–176s. Colocate trains on 2 nodes (16 GPUs) while fully-async trains on 1 node (8 GPUs), so the fully-async `train` column is longer (762–784s vs. 395s), but the saved rollout wait is larger.
* The maximum `rollout/staleness_max` is 2 in all three runs (equal to `stale_steps`), and `rollout/staleness_over_limit` is 0.
* Reward comparison: over 40 steps, the three fully-async runs average 0.719, 0.729, and 0.711 `rollout/reward_mean`, and colocate averages 0.720. Paired per step against colocate, the t values of the differences are −0.06, +0.74, and −0.61, so **the difference is not statistically significant**.

We also ran a comparison between `no-window` with `stale_steps = 1` and `no-window` with `stale_steps = 2`. The `stale_steps = 1` run was configured for 40 steps but only its first 11 steps were recorded, so only the first 11 steps of `stale_steps = 2` are used; although the run is short, it still shows how `stale_steps` affects speed. `stale_steps = 1` averages 1248.9s per step and `stale_steps = 2` averages 1126.0s, 9.8% faster; excluding step 1 they are 1210.1s and 1069.5s, 11.6% faster. The average trainer wait drops from 366.4s to 250.9s. The reward over the first 11 steps is 0.692 and 0.683. **`stale_steps = 2` is faster than `stale_steps = 1`, in the same direction as dapo-math.**

**Summary: on mini-swe, fully-async is 1.83x–2.02x faster than the same-config colocate run (1.86x–2.07x excluding step 1), with no significant reward difference; the gain mainly comes from overlapping colocate's 1417.9s per-step rollout wait with training. Under `no-window`, `stale_steps = 2` is faster than `stale_steps = 1` (1126.0s vs. 1248.9s per step over the first 11 steps).**

### 5.3. Summary

* **The gain of fully-async depends on the task**: fully-async splits the GPUs between rollout and training, so each side has fewer GPUs than colocate and takes longer on its own (training time grows to about 1.9x in both scenarios). The gain comes from overlapping the two sides, and from rollout no longer waiting for the slowest group at the end of every step. <font color="red">**The closer the two sides' times are under fully-async, the smaller the share of step time the trainer spends waiting for data, and the larger the gain.**</font> On mini-swe, the trainer's wait takes 11.0%–17.4% of the step time, and the three fully-async runs are 1.83x–2.02x faster than the same-config colocate run with no significant reward difference; on dapo-math, it takes 19.6%–29.5%, and fully-async is 1.08x–1.17x faster than colocate with partial (steady-state basis).
* **Larger `stale_steps` shortens the steady-state step time**: a larger `stale_steps` gives more capacity, so rollout can prepare more data ahead; when the weight-version span is limited, groups also get later train-by versions, so the trainer waits less for long-tail groups held back by the weight-version limit, and steps get shorter. On dapo-math (capacity only, no weight-version limit), raising `stale_steps` from 1 to 2 with `windowed-fifo` cuts the per-step time excluding the first step from 424.30s to 414.58s (about 2.3%), but step 0 grows from 1470.11s to 1832.71s, so the 100-step average drops by only about 1.4%; on mini-swe, over the first 11 steps under `no-window`, `stale_steps = 2` is 9.8% faster than `stale_steps = 1` (1248.9s→1126.0s). Larger `stale_steps` should be combined with off-policy protection mechanisms.
* Among the sliding window strategies, `windowed-fifo` strikes a good balance between throughput and sample order on dapo-math and is recommended (the configured default is still `no-window`); `no-window` emphasizes throughput more, and `window-gated` strictly limits the window distance from the dispatch side. Choose according to task characteristics.
