# 全异步模式

全异步模式将 rollout（采样）与训练部署在相互独立的机器资源上。rollout 在后台持续生成轨迹：trainer 训练当前 step 时，rollout 已经在生产后面 step 的数据；trainer 每完成一个 step，就从已生成完的 group 里取出下一个 step 的数据开始训练，数据还没准备好时就等待。相较于默认的“整批 rollout 完成后再整批训练”，该模式能够重叠采样与训练，降低两类 GPU 的空闲时间；对于全异步下采样与训练耗时相近、trainer 很少空等数据的任务，收益尤其明显。

需要注意的是，“全异步”并不意味着训练、权重更新和 checkpoint 保存之间完全没有同步边界。每个训练 step 结束时，系统仍会暂停 rollout，清理或等待未完成的请求，依据 `trainer.save_freq` 决定是否保存 checkpoint，将新权重同步至推理引擎，然后恢复后台生产。`stale_steps` 规定一组轨迹从生成第一个 token 到被训练，最多可以相隔几个权重版本，同时决定流水线容量。它也决定 rollout 能领先训练几个 step：trainer 训练第 `s` 个 step 期间新派发的 group，会在第 `s+1` 到第 `s+stale_steps` 个 step 之间被训练。<font color="red">**`stale_steps` 取默认值 `0` 时，训练期间不会派发新的 group，采样与训练没有重叠。**</font>**调度器保证每条轨迹的跨度（训练时的权重版本减去首个 token 的权重版本）不超过 `stale_steps`。** 设置此值越大，轨迹离策略的可能程度越大。由于 rollout 与训练使用的权重可能不同，建议结合 IS correction、M2PO 或 OPSM 等离策略保护机制使用。

建议以 [conf/qwen3_30b_a3b/dapo_h20_1node.yaml](../../conf/qwen3_30b_a3b/dapo_h20_1node.yaml) 作为配置起点。运行前请替换其中的 `hf_model_path`、`prompt_data_path`、`checkpoint_path`、tracking 地址以及 GPU 拓扑，并把 `colocate` 改为 `false`（该示例默认是 colocate 模式）：

```bash
python -m coda.controller.trainer --config-name qwen3_30b_a3b/dapo_h20_1node \
  colocate=false fully_async.enable=true
```

完整可运行的 2 节点全异步配方见 [qwen4_35b_a3b/swe_fully_async_h20_2node](../../conf/qwen4_35b_a3b/swe_fully_async_h20_2node.yaml)（1 个训练节点 + 1 个 rollout 节点）。

## 1.关键参数

下表汇总全异步开关、直接参与异步调度的参数，以及会影响 step 边界清理行为的相关参数。下文统一使用以下符号：`B_i` 表示 `data_sources[i].num_prompts_per_step`，`N_i` 表示 `data_sources[i].num_trajectories_per_prompt`（单数据源时简记为 `B` 与 `N`），`M` 表示 `trainer.mini_batch_size`。

| 参数 | 默认值 | 说明 | 约束或建议 |
| --- | ---: | --- | --- |
| `fully_async.enable` | `false` | 是否启用全异步训练流程。启用后会创建后台 rollout producer、collector 和调度器 `StalenessGuard`。 | 必须同时设置 `colocate: false`。 |
| `fully_async.sliding_window` | `no-window` | 控制 prompt group 的派发与收集策略。可选 `no-window`、`window-gated`、`windowed-fifo`。 | 具体选择方式见第 3 节。 |
| `fully_async.stale_steps` | `0` | 跨度上限，单位是权重版本（每个训练 step 更新一次）；同时决定流水线容量。三种内置策略都会使用该值。 | <font color="red">**必须是 `>= 0` 的整数**</font>，启动时校验，小数会报错。 |
| `colocate` | `true` | rollout 与 trainer 是否复用同一组 GPU。 | 全异步必须设置为 `false`，因此集群需要同时容纳 trainer GPU 与 rollout GPU。 |
| `run_mode` | `default` | 运行入口模式。 | 全异步仅支持 `default`，不支持 `train-only` 或 `rollout-only`。 |
| `data_sources` | `[${data_source}]` | 实际参与运行的数据源列表。 | 支持多数据源（可各自配置 agent/reward/sandbox）；每个数据源维护独立的 `StalenessGuard` 与窗口策略（`capacity = B_i * (1 + stale_steps)`），每个 step 按各自的 `B_i = data_sources[i].num_prompts_per_step` 取出对应数量。 |
| `data_source.num_prompts_per_step` | `64` | 每个数据源计划在每个训练 step 消费的 prompt group 数量 `B_i`，也是该数据源滑动窗口的基准批量。每个 group 包含 `N_i` 条 trajectory。 | 所有数据源的 trajectory 总数 `sum(B_i × N_i)` 必须能被 `M` 整除（单数据源时即 `(B × N) % M == 0`），否则会报错。 |
| `trainer.mini_batch_size` | `64` | 每次 optimizer step 消费的 trajectory 数。trainer 每个 step 从各数据源的 `StalenessGuard` 分别取出 `B_i` 个 group，只发起一次训练，由 worker 切成 `sum(B_i × N_i) / M` 个 mini-batch，和同步模式一致。 | `sum(B_i × N_i) % M == 0`（启动时校验）。 |
| `trainer.num_nodes`、`trainer.num_gpus_per_node` | `1`、`8` | 定义常驻的训练 GPU 池。 | 训练 GPU 总数为两者的乘积，且不与 rollout 复用。 |
| `rollout.num_gpus_per_node`、`rollout.sglang_replicas.*` | 见默认配置 | 定义常驻的 SGLang GPU 池、replica 数量以及每个 replica 的 GPU 数。 | rollout 总 GPU 数按各 replica 类型的 `num_nodes × rollout.num_gpus_per_node` 求和。 |
| `rollout.sampler.num_oversample` | `0` | 同步动态采样使用的额外派发量。 | 全异步必须为 `0`；额外的在途容量统一由 `stale_steps` 控制。 |
| `rollout.partial` | `false` | 是否在 step 边界中止正在生成的请求。设置为 `true` 时取消请求，并将完整 group 放回 datasource buffer；设置为 `false` 时等待所有在途请求完成后再回收。 | 对于长轨迹或多轮 agent，通常建议设置为 `true`，以减少长尾轨迹造成的流水线气泡。 |
| `rollout.mask_offpolicy_in_partial_rollout` | `false` | 恢复 partial trajectory 时，将旧版本已生成 response token 的 `loss_mask` 置为 0。 | 只能在 `rollout.partial: true` 时开启。 |
| `rollout.sglang_args.max_running_requests`、`agentflow.router.max_connections` | 后者为 `512` | 分别限制推理服务和 Router 的并发能力。 | 属于性能调优项，应结合 `B × N` 的最大 trajectory 规模以及每条 trajectory 的多轮请求数设置。 |
| `algorithm.m2po.*` | 默认关闭 | 根据 `old_log_probs - rollout_log_probs` 的二阶矩，过滤偏差最大的 token。 | 不能与 `trainer.use_rollout_log_probs: true` 同时使用。 |
| `algorithm.opsm.*` | 默认关闭 | 当 advantage 为负且 sequence KL 超过阈值时，屏蔽该序列的梯度。 | 可与其他离策略保护机制组合使用；上述示例配置默认只开启了 IS correction，M2PO 与 OPSM 需自行按需开启。 |

`fully_async.stale_steps` 的容量含义如下：

```text
capacity = B * (1 + stale_steps)
```

例如，当 `B=64`、`stale_steps=1` 时，容量为 128 个 prompt group，即最多覆盖 2 个训练 step 的 prompt 数量。每个 group 包含的 trajectory 数量仍由 `N` 决定。增大该参数通常可以提高流水线填充度，但也会增加策略陈旧的风险。

容量只限制组数。跨度上限由 `StalenessGuard` 另外保证，做法见 2.1 节。

**训练与 rollout 共用节点时，`NCCL_CUMEM_ENABLE` 要两边一致**：训练 GPU 和 rollout GPU 在同一节点时，权重同步会在两类进程之间走节点内 NCCL P2P。两端的 `NCCL_CUMEM_ENABLE` 不同，初始权重同步就会报 `Cuda failure 'invalid argument'`。默认情况下两端恰好不同：SGLang 在该变量未设置时会把它设为 `0`，训练进程则使用 NCCL 的默认值（开启）。设置 `trainer.env_vars.NCCL_CUMEM_ENABLE: "0"` 或 `rollout.env_vars.NCCL_CUMEM_ENABLE: "1"` 都可以。开启 `enable_symm_mem` 时，SGLang 会强制把它设为 `1`，此时只能用后一种。训练和 rollout 位于不同节点时，权重同步走 IB 网络，不需要设置。

## 2.原理

全异步模式由三个并发实体组成：

1. **rollout producer**：运行于独立线程及其事件循环中，从 datasource 读取 prompt group，并按照滑动窗口策略将其派发给 AgentFlow ，由AgentFlow对接推理引擎。
2. **collector**：运行于另一个后台线程中。每条 terminal trajectory 完成（成功、失败或被取消）后，先进入 `TrajQueue`；collector 等待同一 prompt 的 `N` 条 trajectory 凑齐，经策略检查后执行过滤和统计，再把有效的完整 group 交给 `StalenessGuard`，标记为就绪。被过滤掉的 group 从 `StalenessGuard` 中删除。
3. **trainer consumer**：运行于主线程中。每个 step 从 `StalenessGuard` 取出 `B` 个就绪 group，整理为训练数据后只发起一次训练调用，由 worker 执行 `(B × N) / M` 次 optimizer update。训练结束后（包括训练报错时）通知 `StalenessGuard` 这些 group 已训练，释放它们占用的位置。

`TrajQueue` 和 `StalenessGuard` 将“trajectory 完成”和“训练消费”解耦：

- `TrajQueue`：AgentFlow → collector。按 `prompt_id` 聚合单条 trajectory，只有凑齐一个 group 后才能出队。
- `StalenessGuard`：记录每个已派发 group 的状态（生成中、就绪、已取走待训练）、派发序号（每派发一个新 group 加 1）和截止版本（见 2.1 节），保存就绪的 `TrajectoryGroup`，并负责派发额度和每步取哪些 group。所有状态由一把锁保护。

![全异步模式架构图](../_static/image/fully-async-architecture.svg)

一个训练 step 的同步关系如下：

1. producer 与 collector 持续运行；trainer 等到有 `B` 个已完成的 group 后一次取出，并对整个 step 训练一次（worker 内部执行 `(B × N) / M` 次 optimizer update）。
2. 训练完成后 trainer 调用 `pause()`。此时恰好消费 `B × N` 条 trajectory。producer 停止派发新请求，并根据 `rollout.partial` 取消或等待未完成的请求；已就绪的 group 留在 `StalenessGuard` 中，可供下一 step 使用。凑齐 `N` 条的 group 放回 datasource buffer，在 `StalenessGuard` 中保留原来的序号和截止版本；没凑齐的 group 被丢弃，从 `StalenessGuard` 中删除。
3. 清理完成后，系统汇总本 step 的 rollout 指标，依据 `trainer.save_freq` 保存 checkpoint（保存时会额外记录就绪但尚未训练的 prompt，以便恢复后重新生成；恢复时这些 prompt 重新计入 `StalenessGuard`），并同步最新模型权重。SGLang 会在更新前刷新旧权重对应的 prefix/KV cache。
4. `resume()` 将 rollout step 加一；同步完成的新权重也会以递增的 `weight_version` 暴露给 SGLang，producer 随后继续生产。SGLang 返回的版本会记录在每个生成 token 以及 trajectory 的首尾版本字段中，用于监控和离策略修正。

训练侧在任何 optimizer update 之前，对整个 step 一次性计算 `old_log_probs`。此时 live actor 权重正好就是上一次推给 rollout 的策略，因此不需要额外的 old policy 快照。代价是一步的 `B` 个 group 要全部就绪才能开始训练，已就绪的部分不能先训练；不过训练第 `s` 步时 rollout 仍可生产后面 step 的数据，这一重叠不受影响。

### 2.1.跨度上限怎样保证

`StalenessGuard` 给每个 group 定一个截止版本：

```text
train_by = 首个 token 的权重版本 + stale_steps
```

group 还没生成出第一个 token 时，用当前权重版本代替首个 token 的版本，每个新 step 开始时更新一次。group 必须在 `train_by` 这一步或更早被训练，这样跨度就不超过 `stale_steps`。

为了让每个 group 都能按时训练，`StalenessGuard` 维持下面的条件：

```text
对每个 o = 0, 1, ..., stale_steps：
    截止版本不晚于“当前版本 + o”的未训练 group 数  <=  本步剩余训练位置 + o × B
```

“未训练 group”包括生成中和已就绪的 group。每步的训练位置是 `B` 个。

- **派发**：新派发的 group 截止版本都是“当前版本 + `stale_steps`”，只计入 `o = stale_steps` 这一条，其他各条统计的 group 不变。所以派发数量取策略给出的数量与 `本步剩余训练位置 + stale_steps × B − 未训练 group 数` 中的较小值，就能保证条件仍然成立。
- **取数据**：trainer 按 `train_by` 从早到晚挑 `B` 个就绪 group（截止版本相同时按数据集顺序），并逐项检查取走之后剩下的 group 是否仍满足上面的条件。不满足时 trainer 继续等待，直到截止版本最早的 group 就绪。截止版本早的慢 group 因此不会被后来的 group 一直越过。
- **step 边界放回的 group**：重新派发时沿用原来的序号和截止版本，跨度仍从它最早生成的 token 算起。

如果某个 group 迟迟不能就绪，trainer 等到 `rollout.sampler.timeout` 后报 `TimeoutError`；如果条件已经无法满足（例如某个 group 的截止版本已过），报 `StalenessInfeasible`。两种情况都不会把跨度超限的数据交给训练。

## 3.滑动窗口策略

三种策略均以 prompt group 为计数单位。记：

- `R`：已派发、尚未被 collector 收集的 group 数；
- `Q`：已就绪、尚未被 trainer 取走的 group 数；
- `P`：已被 trainer 取走、尚未训练完的 group 数；
- `C = B × (1 + stale_steps)`。

策略只决定“想派发多少”和“哪些完成的 group 可以收集”。**派发数量最终还要经过 2.1 节的截止版本检查，所以三种策略的跨度上限都是 `stale_steps`。**

| 策略 | 派发约束 | 收集约束 | 主要取舍 |
| --- | --- | --- | --- |
| `no-window` | `R + Q + P <= C` | 任意已完成 group | 吞吐优先，完成顺序偏差最大 |
| `window-gated` | `R + Q + P <= C`，且下一派发序号与最老未收集序号的差小于 `C` | 任意已完成 group | 从源头限制慢样本被跨越的距离 |
| `windowed-fifo` | `R + Q + P <= C` | 只收集当前最老未完成序号起的前 `B` 个序号 | 派发积极，但训练样本顺序更接近 FIFO |

三种内置策略之外，还可以注册自己的策略，见[自定义滑动窗口策略开发指南](./custom-sliding-window.md)。

### 3.1.no-window

`no-window` 仅控制总容量：

```text
dispatch_count = max(0, C - R - Q - P)
```

任何率先完成的完整 group 都可以被收集。因此，慢请求不会阻塞后续 prompt，通常能够获得最高的 GPU 利用率；但训练数据会更偏向容易完成或长度较短的样本，对原始数据顺序的保持也最弱。

适用场景：优先追求吞吐量、任务长度较为均匀、对数据顺序不敏感，或已启用较强离策略修正的任务。在该策略下，`stale_steps` 直接表示额外的全局在途/缓冲容量。

### 3.2.window-gated

`window-gated` 为每个派发的 group 分配单调递增的序号，并同时施加以下两项约束：

```text
next_seq - oldest_uncollected_seq < C
R + Q + P <= C
```

`next_seq` 是下一个新 group 将拿到的序号，`oldest_uncollected_seq` 是最老的未收集 group 的序号。

如果窗口中最早的 prompt 迟迟未完成，即使后续 prompt 已完成并被消费，也无法继续无限派发新的 prompt。只有最早未完成序号前移后，窗口才能继续滑动；收集端仍允许窗口内任意已完成的 group 被收集。

适用场景：需要限制请求被后续数据跨越的最大距离，降低完成时间差异造成的采样偏置，同时允许窗口内乱序完成。其代价是单个极慢的 group 可能降低 rollout 利用率。在该策略下，`stale_steps` 会直接扩大“最早未完成序号到下一个待派发序号”之间的窗口。窗口 `C` 与容量相同，并且 `R + Q + P <= C` 已经限制了在途组数，所以这个窗口只在最老的未收集 group 之后又有大量 group 被收集并训练完时才会起作用。

### 3.3.windowed-fifo

`windowed-fifo` 的派发容量与 `no-window` 相同，即 `R + Q + P <= C`；两者的区别在于收集端。假设当前最早未完成序号为 `min_seq`，某个完整 group 的序号为 `seq`，只有满足下式的 group 才能从 `TrajQueue` 被收集：

```text
seq - min_seq < B
```

因此，该策略并不是严格的逐条 FIFO，而是**以一个训练 step 的 prompt 数 `B` 作为收集窗口**：窗口内仍允许乱序完成；窗口外的 group 即使率先完成，也会保留在 `TrajQueue` 中，直到前部窗口向前滑动。

适用场景：希望训练顺序更接近数据集原始顺序，或减少短样本优先进入训练所引入的偏差，同时不希望像 `window-gated` 一样直接限制后续请求的派发。`stale_steps` 仅扩大总派发容量 `C`；收集窗口始终为 `B`，不会随 `stale_steps` 改变。需要注意的是，窗口外已完成的 group 会暂存在 `TrajQueue` 中，仍然计入 `R` 和总容量，同时会占用 queue 内存，并可能造成队首阻塞。

## 4.统计指标

全异步模式会在每个 step 的 `pause()` 完成后，上报以下新增或需要重点关注的指标：

| 指标 | 含义 | 解读 |
| --- | --- | --- |
| `rollout/ready_groups` | step 边界清理完成时，`StalenessGuard` 中已就绪、尚未被 trainer 取走的 prompt group 数量。 | 如果长期为 0 且 `timing/rollout` 较高，说明 trainer 经常等待数据；如果持续较大，则说明 rollout 生产领先，内存占用可能上升。 |
| `rollout/staleness_max`、`rollout/staleness_mean` | 本 step 训练的 trajectory 中，`当前 step − start_rollout_weight_version`（trajectory 首个 token 的权重版本）的最大值与平均值。 | 最大值不应超过 `stale_steps`。 |
| `rollout/staleness_over_limit` | 上述跨度超过 `stale_steps` 的 trajectory 比例。 | 正常为 0。 |
| `rollout/staleness_missing_version` | 没有记录首个 token 版本（版本为 `-1`）的 trajectory 数，不参与上面三个指标的计算。 | 持续不为 0 时，应检查 SGLang 是否返回了 `weight_version`。 |
| `rollout/filter_drop` | 本 step 内由 collector 经 `rollout.filter` 丢弃的 prompt group 数量（同步 dynamic 采样与全异步统一为该指标）。 | 如果持续偏高，应检查 reward/status 过滤条件以及数据质量。 |
| `rollout/partial_ratio` | 本 step 中由 trainer 消费的 trajectory 里，首个与最后一个生成响应所使用的 `weight_version` 不同的比例。 | 用于衡量单条 trajectory 是否跨越权重更新边界；值为 0 并不等同于完全 on-policy，仅表示首尾版本未发生变化。 |
| `rollout/partial_span_max` | 本 step 已消费 trajectory 中，`end_rollout_weight_version - start_rollout_weight_version` 的最大值。 | 大于 1 表示至少存在一条轨迹跨越了多个权重版本，需要检查 partial 恢复和离策略修正。 |
| `rollout/partial_restored_count` | step 清理时，被放回 datasource buffer 且属于完整 prompt group 的 trajectory 数量；仅在存在待回收数据时上报。 | “完整”表示同一 prompt 已凑齐 `N` 条 trajectory，并不代表每条 trajectory 都已完成生成。该值除以 `N` 即为恢复的 group 数量。 |
| `rollout/partial_dropped_incomplete_count` | step 清理时，由于未凑齐 `N` 条而无法恢复并被丢弃的 trajectory 数量；仅在存在待回收数据时上报。 | 数值偏高说明 step 边界经常打断同一 prompt 的部分 trajectory。 |
| `timing/pause_delay` | trainer 发出 pause 后，等待 producer 取消或等待请求、清空 `TrajQueue`，并把凑齐的 group 放回数据源所花费的总时间。 | 当 `rollout.partial: false` 时，该指标还包含等待全部在途请求完成的时间，数值可能较大。 |
| `perf/wait_ratio` | trainer **非训练时间**占「等待 + 训练」时间之和的比例，即 `wait / (wait + timing/train)`。其中 `wait` 通过 `inverse_timer` 在训练区间之外累加（取数、处理 trajectory、teacher、pause 等待等），仅用于派生该比例、不单独上报。 | 越高说明训练越常被 rollout 生产饿等，可考虑提升 rollout 并发或放宽 staleness。 |

此外，在全异步模式下，`timing/rollout`、`timing/process_traj`、`timing/teacher`（如启用）、`timing/train`、`timing/step`、`timing/save_ckpt` 和 `timing/update_weights` 都按 step 记录一次。

与 colocate/同步模式相比，以下指标的统计方式或含义有所不同：

- `rollout/partial_ratio` 与 `rollout/partial_span_max`：同步模式基于当前整批 accepted groups 统计；全异步模式则基于该 step 从 `StalenessGuard` 中实际取出的 trajectory 统计。
- `train/loss`、`train/pg_loss`、`train/entropy`、`train/grad_norm`、`train/approx_kl`、`train/clip_ratio`、`train/dual_clip_ratio`、`train/nan_ratio` 以及 `train/is_*` 等训练指标：全异步模式每个 step 只训练一次，因此这些指标的上报方式和同步/colocate 模式完全一致（由 worker 在本 step 的各 mini-batch 上取平均）。
- `timing/rollout`：在全异步模式下，该指标主要表示 trainer 等待 `StalenessGuard` 凑出一批可训练的 group 并取走的墙钟时间，而不是后台推理引擎完成整批生成的耗时。截止版本最早的 group 还没就绪时，trainer 会一直等它，所以长尾 group 会直接体现在这个指标上。应结合 `rollout/ready_groups` 和 `timing/pause_delay` 综合分析。
- 全异步模式不会执行 colocate 模式中的 `offload_rollout`、`onload_train`、`offload_train`、`onload_rollout_weights` 和 `onload_rollout_kv` 阶段，因此不会产生相应的 timing 指标。全异步模式在独立 GPU 上常驻模型，并在 step 边界直接更新 rollout 权重。

## 5.测试结果

### 5.1.dapo-math（长响应数学任务）

#### 5.1.1.实验设置

本节数据只用 `stale_steps` 限制流水线容量 `int(B × (1 + stale_steps))`，<font color="red">**不限制实际轨迹跨越的权重版本数**</font>。表中“就绪待取 group 数”是已经生成完、还没被 trainer 取走的 group 数量；“跨权重版本轨迹比例”是首个与最后一个生成 token 的权重版本不同的轨迹所占比例；“step 边界恢复的轨迹数”是 step 结束时被打断、已凑齐整组并放回数据源继续生成的轨迹条数。这三列在表中均取最后一个 step 的值。

* Machine: 2 × H20（共 16 GPU）
* Model: Qwen3-30B-A3B（bf16，TP=4，PP=2，EP=4）
* Algorithm: GRPO + IS correction + M2PO + OPSM
* Dataset: dapo-math-17K
* Rollout length: `max_response_length = 20K` tokens
* Engine: SGLang + Megatron
* `num_prompts_per_step = 64`、`num_trajectories_per_prompt = 8`、`mini_batch_size = 128`
* Total steps: 100

**资源分配**：

* `colocate` 模式：16 GPU 全部同时承载 trainer 与 rollout。
* `fully_async` 模式：`trainer.num_nodes = 1`（8 GPU）+ `rollout.sglang_replicas.regular.num_nodes = 1`（8 GPU，`num_gpus_per_replica = 4`，共 2 个 replica）。

所有全异步实验均设置 `rollout.partial = true` 与 `rollout.mask_offpolicy_in_partial_rollout = true`。由于 step 0 需要额外完成 SGLang 侧的首轮 prefix cache 预热、KV cache 初始化以及全异步 buffer 首次填充，其耗时明显高于稳态；因此下文同时给出完整 100 step 与去掉 step 0 后的 99 step 两种口径的加速比（下文称去掉 step 0 的口径为稳态口径）。

#### 5.1.2.全异步 vs colocate

| config | resource | avg step (100 steps) | speedup | avg step (excl. step 0) | speedup (excl. step 0) |
|:---:|:---:|:---:|:---:|:---:|:---:|
| colocate | 16 | 580.79 | 1.00x | 578.63 | 1.00x |
| colocate + partial | 16 | 489.63 | 1.19x | 486.34 | 1.19x |
| fully_async (no-window, stale_steps = 1) | 8:8 | 454.50 | 1.28x | 451.74 | 1.28x |
| fully_async (windowed-fifo, stale_steps = 1) | 8:8 | 434.76 | 1.34x | 424.30 | 1.36x |
| fully_async (windowed-fifo, stale_steps = 2) | 8:8 | 428.76 | 1.36x | 414.58 | 1.40x |

在最佳配置（`windowed-fifo`、`stale_steps = 2`）下，端到端 100 step 平均每步耗时由 580.79s 降至 428.76s（1.36x）；如果剔除首个 step 的冷启动开销，稳态加速比可达 1.40x。相较于同样启用 partial rollout 的 colocate baseline，稳态每步平均耗时缩短约 15%。

#### 5.1.3.滑动窗口策略消融

固定 `stale_steps = 1`、8:8 资源分配、`rollout.partial = true`，切换 `sliding_window` 并与 colocate 对齐比较：

|         config          | avg step (100) | speedup | avg step (excl. step 0) | speedup (excl. step 0) | 就绪待取 group 数 | 跨权重版本轨迹比例 | step 边界恢复的轨迹数 |
|:-----------------------:|:--------------:|:-------:|:-----------------------:|:----------------------:|:-----------------:|:-------------:|:------------------------:|
|   colocate (baseline)   |     580.79     |  1.00x  |          578.63         |          1.00x         |         -         |     0.000     |             -            |
|      no-window          |     454.50     |  1.28x  |          451.74         |          1.28x         |         27        |     0.834     |            808           |
|     windowed-fifo       |     434.76     |  1.34x  |          424.30         |          1.36x         |         13        |     0.852     |            920           |

* 两种滑动窗口策略相对 colocate 均取得 1.28x–1.36x 的加速；`windowed-fifo` 比 `no-window` 每步耗时再少约 4.3%（100 step 口径）到 6.1%（去掉 step 0 口径）。
* `windowed-fifo` 的就绪待取 group 数显著更小（13 vs 27）：收集窗口约束把已完成但序号靠后的 group 留在 `TrajQueue` 中，trainer 消费与 rollout 生产更同步；`no-window` 允许快样本无限制入队，缓冲更容易被完成早的短样本填满。
* 两者 partial 恢复的规模接近：跨权重版本轨迹比例为 0.834 和 0.852，step 边界恢复的轨迹数为 808 和 920。
* dapo-math 上建议使用 `windowed-fifo`（`fully_async.sliding_window` 的配置默认值仍是 `no-window`）；`no-window` 适合样本长度较均匀、对采样顺序不敏感或已启用较强离策略修正的任务。

#### 5.1.4.stale_steps 消融

固定 `sliding_window = windowed-fifo`、8:8 资源分配、`rollout.partial = true`，扫描 `stale_steps` 并与 colocate 对齐比较：

|      config       | pipeline capacity `int(B × (1 + stale_steps))` | avg step (100) | speedup | avg step (excl. step 0) | speedup (excl. step 0) | 就绪待取 group 数 | step 边界恢复的轨迹数 |
|:-----------------:|:----------------------------------------:|:--------------:|:-------:|:-----------------------:|:----------------------:|:-----------------:|:------------------------:|
| colocate (baseline) |                     -                  |     580.79     |  1.00x  |          578.63         |          1.00x         |         -         |             -            |
|   stale_steps = 1 |                    128                   |     434.76     |  1.34x  |          424.30         |          1.36x         |         13        |            920           |
|   stale_steps = 2 |                    192                   |     428.76     |  1.36x  |          414.58         |          1.40x         |         18        |           1392           |

* `stale_steps` 由 1 提升到 2，稳态口径（去掉 step 0）加速比从 1.36x 提升至 1.40x，稳态 avg step 从 424.30s 降至 414.58s，缩减约 2.3%。相对 colocate 的整体收益主要来自“生成与训练重叠”，`stale_steps` 主要提供额外的 buffer 深度以吸收 rollout 抖动。
* 100 step 口径下的加速比提升（1.34x → 1.36x）小于稳态口径（1.36x → 1.40x）：更深的 buffer 需要更长时间填充，`stale_steps = 2` 的 step 0 耗时高达 1832.71s，明显高于 `stale_steps = 1` 的 1470.11s，抵消了后续 step 的稳态收益。训练步数越多，端到端加速比会越接近稳态口径。
* step 边界恢复的轨迹数从 920 提升至 1392，说明更宽的 staleness 让更多轨迹跨越权重更新恢复。相应的离策略偏差需要通过 partial loss mask（`rollout.mask_offpolicy_in_partial_rollout`）以及 IS correction / M2PO / OPSM 组合控制，不建议在缺少这些保护机制时盲目放大。

**小结：dapo-math 上全异步相对不开 partial 的 colocate 快 1.28x–1.36x（去掉首个 step 后 1.28x–1.40x），稳态每步耗时比开启 partial 的 colocate 再降 7%–15%；只限制容量不限制权重版本时，`windowed-fifo` 把 `stale_steps` 从 1 增到 2，稳态 step 时间下降约 2.3%（424.30s→414.58s），但 step 0 从 1470.11s 增到 1832.71s。**

### 5.2.mini-swe（多轮 Agent 任务）

本节数据用同时限制流水线容量和实际轨迹权重版本跨度的调度测得。

#### 5.2.1.实验设置

* Machine: 2 × H20（共 16 GPU）
* Model: Qwen4-35B-A3B（bf16）
* Dataset: R2E-Gym（mini-swe 多轮 Agent，使用沙箱）
* Engine: SGLang + Megatron
* `num_prompts_per_step = 32`、`num_trajectories_per_prompt = 8`
* Total steps: 40
* `rollout.sampler.num_oversample = 0`
* 所有实验均设置 `rollout.partial = true` 与 `rollout.mask_offpolicy_in_partial_rollout = true`，不保存 checkpoint（`trainer.save_freq = -1`）

**资源分配**：

* `colocate` 模式：`trainer.num_nodes = 2`，16 GPU 全部同时承载 trainer 与 rollout。
* `fully_async` 模式：`trainer.num_nodes = 1`（8 GPU）+ rollout 1 个节点（8 GPU）。

三组全异步都设置 `fully_async.stale_steps = 2`，`fully_async.sliding_window` 分别为 `no-window`、`window-gated`、`windowed-fifo`。

#### 5.2.2.全异步 vs colocate

| run | resource | avg step (40 steps) | speedup | avg step (excl. step 1) | speedup (excl. step 1) | rollout / wait | train | total | reward |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| colocate | 16 | 1859.6 | 1.00x | 1849.1 | 1.00x | 1417.9 | 395.0 | 20.66 h | 0.720 |
| fully_async (no-window, stale_steps = 2) | 8:8 | 1014.2 | 1.83x | 996.8 | 1.86x | 176.0 | 784.3 | 11.27 h | 0.719 |
| fully_async (window-gated, stale_steps = 2) | 8:8 | 948.8 | 1.96x | 930.3 | 1.99x | 133.3 | 762.2 | 10.54 h | 0.729 |
| fully_async (windowed-fifo, stale_steps = 2) | 8:8 | 922.2 | 2.02x | 892.0 | 2.07x | 101.6 | 767.9 | 10.25 h | 0.711 |

（时间单位：秒。`rollout / wait`：全异步为 trainer 等待并取出一批 group 的 `timing/rollout`，colocate 为整步 rollout 的 `timing/rollout`。`reward` 为 40 步 `rollout/reward_mean` 的平均值。）

* **三组全异步比同配置的 colocate 快 1.83x–2.02x**（去掉第 1 步后 1.86x–2.07x）。三组中 `windowed-fifo` 平均整步最短（922.2s），`no-window` 最长（1014.2s）。差距主要来自少数长尾 step：某个 group 的轨迹迟迟不结束，到了它的截止版本还没就绪，trainer 只能停下等它（见 2.1 节）。`no-window` 有两步分别等了 1851s 和 3087s，`window-gated` 有一步等了 3332s，除第 1 步外，`windowed-fifo` 最长的一步等了 867s。其余 32 个没有长时间等待的 step，三组平均整步为 863.4s、840.7s、831.3s，相差在 4% 以内。三种策略取数据时都按截止版本挑选 group，长尾 group 落在哪一步由采样决定，每组只运行了一次，<font color="red">**这里的快慢不能当作策略之间的固定差异**</font>。
* colocate 每步 1859.6s 里有 1417.9s 在等 rollout：每步要等 32 个 group 里最慢的那个。全异步三组的等待降到 102–176s。colocate 训练用 2 个节点（16 GPU），全异步只用 1 个节点（8 GPU），所以全异步的 `train` 列较长（762–784s 对 395s），但节省的 rollout 等待更多。
* 三组的 `rollout/staleness_max` 最大都是 2（等于 `stale_steps`），`rollout/staleness_over_limit` 为 0。
* reward 对照：三组全异步 40 步的 `rollout/reward_mean` 平均为 0.719、0.729、0.711，colocate 为 0.720。与 colocate 逐 step 配对相比，差值的 t 值分别为 −0.06、+0.74、−0.61，**统计上没有差别**。

另外，我们还做了一组 `no-window`、`stale_steps = 1` 和 `no-window`、`stale_steps = 2` 的对照实验。`stale_steps = 1` 那组配置为 40 步，实际只记录了前 11 步，因此 `stale_steps = 2` 也只取前 11 步比较，步数虽少，也能看出 `stale_steps` 对速度的影响。`stale_steps = 1` 平均每步 1248.9s，`stale_steps = 2` 为 1126.0s，快 9.8%；去掉第 1 步后分别为 1210.1s 和 1069.5s，快 11.6%。trainer 平均等待从 366.4s 降到 250.9s。前 11 步的 reward 为 0.692 和 0.683。**`stale_steps = 2` 比 `stale_steps = 1` 快，方向与 dapo-math 一致。**

**小结：mini-swe 上全异步相对同配置 colocate 快 1.83x–2.02x（去掉第 1 步后 1.86x–2.07x），reward 无显著差别；收益主要来自把 colocate 每步 1417.9s 的 rollout 等待与训练重叠。`no-window` 下 `stale_steps = 2` 比 `stale_steps = 1` 快（前 11 步每步 1126.0s 对 1248.9s）。**

### 5.3.小结

* **全异步的收益与任务有关**：全异步把 GPU 分给 rollout 和训练两侧，每侧的 GPU 都比 colocate 少，单侧耗时会变长（两个场景的训练耗时都涨到约 1.9 倍）。收益来自两侧重叠，以及 rollout 不必在每步末尾等最慢的 group。<font color="red">**全异步下两侧耗时越接近，trainer 等待数据的时间占比越低，收益越大。**</font>mini-swe 中 trainer 等待占步时 11.0%–17.4%，三组全异步比同配置 colocate 快 1.83x–2.02x，reward 无显著差别；dapo-math 中占 19.6%–29.5%，全异步比开启 partial 的 colocate 快 1.08x–1.17x（稳态口径）。
* **增大 `stale_steps`，稳态 step 时间下降**：`stale_steps` 越大，容量越大，rollout 能提前准备的数据越多；限制权重版本时，group 的截止版本也越晚，因权重版本限制等待长尾 group 的情况越少，step 时间越短。dapo-math 上（只限制容量不限制权重版本），`windowed-fifo` 的 `stale_steps` 从 1 增到 2，去掉首个 step 后每步从 424.30s 降到 414.58s（约 2.3%），但 step 0 从 1470.11s 增到 1832.71s，100 step 平均只降约 1.4%；mini-swe 上 `no-window` 的前 11 步，`stale_steps = 2` 比 `stale_steps = 1` 快 9.8%（1248.9s→1126.0s）。增大 `stale_steps` 需配合离策略保护机制使用。
* 滑动窗口策略中，`windowed-fifo` 在 dapo-math 上于吞吐与样本顺序之间取得较好折中，推荐使用（配置默认值仍是 `no-window`）；`no-window` 更强调吞吐，`window-gated` 从派发端严格限制窗口距离，视任务特性选择。
