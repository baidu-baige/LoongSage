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

`draft_model_path` 对 eagle/eagle3/standalone/dflash 必填；`dspark` 在 target
checkpoint 自带 draft 时可以不填；`nextn` 可以使用 target checkpoint 内的 MTP
权重；`ngram` 不需要 draft 路径；`uno` 需要 `options.uno_lora_path`。

## Draft 加载格式

`conf/default.yaml` 默认 `rollout.sglang_args.load_format: dummy`，因为 target
权重由 trainer 后续推送。P1 不同步 draft，所以 draft 必须从自己的 checkpoint
加载真实权重。`draft_load_format` 默认 `null`：target 使用 `dummy` 时内建逻辑
强制 `speculative_draft_load_format: auto`，其他情况由 SGLang 沿用 target 的
加载格式。显式设置 `draft_load_format: dummy` 会在启动时被拒绝。

## PD 分离

- regular 模式：regular replica 开启投机解码；
- PD 模式：`apply_to: auto` 选择 decode replica 作为投机目标。SGLang 的
  EAGLE-family PD handoff 需要 prefill 侧使用相同的投机参数来产出 draft seed
  元数据与 hidden states，因此完整的投机参数会同时注入 prefill 和 decode；
  `ngram` 不需要 draft handoff，只注入 decode；
- `apply_to` 可显式设为 `regular` 或 `decode`；`prefill` 不是合法目标。

## 指标

SGLang 在每个请求结束时把投机计数写进 `meta_info`（`spec_verify_ct`、
`spec_num_correct_drafts`、`spec_num_proposed_drafts`）。Router 按轮累加到
trajectory 上，rollout sampler 再按 step 汇总，随其他 `rollout/*` 指标一起上报：

| 指标 | 含义 |
| --- | --- |
| `rollout/spec_accept_length` | 投机轮次的 `completion_tokens` 总和 / `spec_verify_ct` 总和，即每次 verify 平均产出的 token 数（含 bonus token） |
| `rollout/spec_accept_rate` | `spec_num_correct_drafts` 总和 / `spec_num_proposed_drafts` 总和 |
| `rollout/spec_verify_count` | 本 step 的 verify 次数总和 |

多数据源时另有 `rollout_per_ds/ds<i>_spec_*`。指标是总和之比，长请求按 verify
次数加权；不依赖 SGLang 的 `/metrics` 端点，也不需要开启 `enable_metrics`。

统计口径与其他 `rollout/*` 指标一致：只统计本 step 完成并进入 sampler 的
trajectory。被 abort 的请求不写入 trajectory，不计入；partial rollout 跨 step
续跑的 trajectory 在完成的那个 step 一次性计入。

## 限制

- draft 冻结；长跑 RL 中 target 策略漂移会降低 acceptance，联合训练见 #105。
- 与 R3（`trainer.use_rollout_routing_replay`）、多模态、QAT 的组合尚未验证。
- P1 不支持 per-replica 不同算法。
