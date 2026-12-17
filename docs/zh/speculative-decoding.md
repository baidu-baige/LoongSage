# 投机解码（Rollout 加速，P1）

P1 把投机解码实现为内建的 **serving-only** rollout 能力：SGLang 用冻结的 draft
模型加速生成，LoongSage 不训练、不更新 draft。Draft/MTP 联合训练单独跟踪
（issue #105）。

## 启用

```yaml
speculative:
  rollout:
    enable: true
    apply_to: auto   # auto|regular|decode；auto = regular，PD 模式为 decode
    algorithm: eagle3
    draft_model_path: /path/to/draft
    num_steps: 3
    eagle_topk: 1
    num_draft_tokens: 4
```

投机解码内建在 rollout 路径中，没有 `rollout.extensions` 插件列表。默认
`speculative.rollout.enable: false`，行为与 main 完全一致。

## 支持的算法

`algorithm` 使用小写，内部映射为 SGLang 枚举：

| 配置 | SGLang |
| --- | --- |
| `eagle` | `EAGLE` |
| `eagle3` | `EAGLE3` |
| `nextn` | `NEXTN` |
| `standalone` | `STANDALONE` |
| `ngram` | `NGRAM` |
| `dflash` | `DFLASH` |
| `dspark` | `DSPARK` |
| `uno` | `UNO` |

`draft_model_path` 对 eagle/eagle3/standalone/dflash/dspark 必填；`nextn`
可以使用 target checkpoint 内的 MTP 权重；`ngram` 不需要 draft 路径；`uno`
需要 `options.uno_lora_path`。

## Draft 加载格式

`conf/default.yaml` 默认 `rollout.sglang_args.load_format: dummy`，因为 target
权重由 trainer 后续推送。P1 不同步 draft，所以 draft 必须从自己的 checkpoint
加载真实权重。内建逻辑会在 target 使用 `dummy` 时强制
`speculative_draft_load_format: auto`；显式设置 `draft_load_format: dummy`，或
需要加载 draft checkpoint 的算法（`ngram` 除外）没有可用 checkpoint 的配置，
会在启动时被拒绝。

## PD 分离

- regular 模式：regular replica 开启投机解码；
- PD 模式：`apply_to: auto` 选择 decode replica 作为投机目标。SGLang 的
  EAGLE-family PD handoff 需要 prefill 侧使用相同的投机参数来产出 draft seed
  元数据与 hidden states，因此 prefill 会同步内建的协调参数（不执行
  verify/加速）；指标采集仍跳过 prefill；`ngram` 不需要 draft handoff，保持
  decode-only，prefill 删除 `speculative_*`；
- `apply_to` 可显式设为 `regular` 或 `decode`；`prefill` 不是合法目标。

## 指标

driver 从 node-0 engine 采集原始 `/get_server_info` 与 `/metrics`，上报：

| 指标 | 含义 |
| --- | --- |
| `rollout/speculative/accept_length` | 每次 verify 的平均接受 token 数 |
| `rollout/speculative/accept_rate` | draft token 接受率 |
| `rollout/speculative/verify_count` | verify 调用计数增量 |
| `rollout/speculative/accept_length/<worker_type>` | 按 regular/decode 拆分 |

`verify_count` 使用两次采集之间 `sglang:spec_verify_calls_total` 的计数增量；
`accept_length` 与 `accept_rate` 按该增量加权，而不是直接平均各引擎的 Gauge。
指标在 rollout/weight-version 边界采集；采集失败只告警，不影响训练。

## 限制

- draft 冻结；长跑 RL 中 target 策略漂移会降低 acceptance，联合训练见 #105。
- R3（`trainer.use_rollout_routing_replay`）与多模态默认拒绝；验证后再设置
  `speculative.rollout.allow_unverified_combinations: true`。
- Score Centering 要求关闭投机解码。
- QAT 会告警；需要确认 draft 量化格式兼容。
- P1 不支持 per-replica 不同算法。
