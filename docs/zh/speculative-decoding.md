# 投机解码（Rollout 加速，P1）

P1 把投机解码实现为内建的 **serving-only** rollout 能力：SGLang 用冻结的 draft
模型加速生成，LoongSage 不训练、不更新 draft。Draft/MTP 联合训练单独跟踪
（issue #105）。

## 启用

投机解码直接使用 SGLang 自己的 `speculative_*` `ServerArgs` 字段，和其他 SGLang
参数一样写在 `rollout.sglang_args` 里，由 SGLang 在启动时校验。默认没有任何
`speculative_*` 字段，rollout 不开投机解码。

```yaml
rollout:
  sglang_args:
    speculative_algorithm: EAGLE3   # EAGLE|EAGLE3|NEXTN|STANDALONE|NGRAM|DFLASH|DSPARK|UNO
    speculative_draft_model_path: /path/to/draft
    speculative_num_steps: 3
    speculative_eagle_topk: 1
    speculative_num_draft_tokens: 4   # eagle_topk=1 时为 num_steps + 1
    speculative_draft_load_format: auto   # 必须设置，见「Draft 加载格式」
```

`conf/default.yaml` 里没有 `speculative_*` 字段，命令行覆盖时要加 `+`，例如
`+rollout.sglang_args.speculative_algorithm=NEXTN`。

`NEXTN` 用 target checkpoint 自带的 MTP 层做 draft，不需要 draft 路径；EAGLE、
EAGLE3、STANDALONE 需要 `speculative_draft_model_path`。其他算法专用字段（例如
UNO 的 `uno_lora_path`）同样是普通的 SGLang 字段，完整列表见
`sglang.srt.server_args.ServerArgs`。

要显式设置 `max_running_requests`。开启任何投机算法后，如果没设这个字段，SGLang
会把每个 replica 的 `max_running_requests` 重置为 48，远低于一个 RL step 常见的并发
trajectory 数。按单个 replica 的并发峰值设置；值越大，从 KV cache 里占走的显存越多
（混合线性注意力模型还会占用投机状态缓存）。

## 选择 `speculative_num_steps`

draft 步数越多，acceptance length 越高，但每次 verify 也越贵，而且一个 replica
同时解码的请求越多，这部分开销越大。同步 rollout 里一个 step 的所有请求同时开始，
所以 step 的前半段并发高、上下文短，多猜的 token 省下的时间抵不过验证它们的开销。
上下文越长，每个 token 的验证开销越低，所以长的 agent 轨迹更适合多猜几步。

实测 rollout 加速（base rollout 时间 / 开投机后的 rollout 时间 − 1），NEXTN，
`speculative_eagle_topk: 1`，8 × H20，两个 TP4 replica：

| 场景 | 1 步 | 2 步 | 3 步 |
| --- | --- | --- | --- |
| Qwen4-35B-A3B，DAPO 32 × 8，只做 rollout 3 步，每种设置跑一次 | +28%（accept 1.81） | +30%（accept 2.27） | +17%（accept 2.44） |
| Qwen3.8-27B，mini-SWE 32 × 8，一半轨迹完成的时刻 | +10%~+18% | 未测 | +12%~+20% |

SWE 的范围来自和两次 base 运行分别比较，两次 base 本身相差 7%。换模型或场景时，
每种设置用 `run_mode=rollout-only` 跑几步，比较 `timing/rollout` 和
`rollout/spec_accept_length` 再选。

## 配方

| 配方 | 模型 | 算法 | 资源 |
| --- | --- | --- | --- |
| [qwen3_4b/dapo_spec_h20_1node](../../conf/qwen3_4b/dapo_spec_h20_1node.yaml) | Qwen3-4B，DAPO 数学 | EAGLE3（单独的 draft checkpoint） | 单机 8×H20 |
| [qwen4_35b_a3b/dapo_spec_h20_1node](../../conf/qwen4_35b_a3b/dapo_spec_h20_1node.yaml) | Qwen4-35B-A3B，DAPO 数学 | NEXTN（checkpoint 自带的 MTP 层） | 单机 8×H20 |
| [qwen3.8_27b/swe_spec_h20_1node](../../conf/qwen3.8_27b/swe_spec_h20_1node.yaml) | Qwen3.8-27B，mini-SWE（R2E-Gym） | NEXTN（checkpoint 自带的 MTP 层） | 单机 8×H20 |

## Draft 加载格式

凡是有 draft 模型的算法（`NGRAM` 以外的都算），都要设置
`speculative_draft_load_format: auto`。LoongSage 不会替你设置。

`conf/default.yaml` 默认 `rollout.sglang_args.load_format: dummy`，因为 target
权重由 trainer 后续推送。P1 不同步 draft，所以 draft 必须从自己的 checkpoint
加载真实权重。SGLang 在 `speculative_draft_load_format` 未设置时会沿用 target
的加载格式，所以不设这个字段，draft 就是随机权重。

## PD 分离

`rollout.sglang_args` 作用于所有 replica，`rollout.sglang_replicas.<role>.sglang_args`
只覆盖对应角色。

- EAGLE 系列算法：SGLang 的 PD handoff 需要 prefill（产出 draft seed 元数据与
  hidden states）和 decode 使用相同的投机参数，所以写在 `rollout.sglang_args` 里；
- `NGRAM` 不需要 draft handoff，只写在 `rollout.sglang_replicas.decode.sglang_args` 里。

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
- 不同 replica 使用不同算法的组合尚未验证。
