# 自定义滑动窗口策略开发指南

本文说明如何在全异步模式下新增一个滑动窗口策略，用于控制 prompt group 的派发与收集节奏。策略同样是 **"注册表 + 配置驱动"**：继承基类、加一个装饰器，即可通过 `fully_async.sliding_window` 引用。三种内置策略（`no-window` / `window-gated` / `windowed-fifo`）的语义、取舍与适用场景见[全异步模式](./fully-async-mode.md)第 3 节。

## 1. 开发步骤

策略实现在 [rollout_sampler.py](../../coda/controller/rollout_sampler.py) 的 `WindowPolicy` 一节。策略本身是无状态的：派发额度、序号、截止版本和组的状态都由 `StalenessGuard` 维护。

下文 `B` 表示 `data_sources[0].num_prompts_per_step`，`stale_steps` 指 `fully_async.stale_steps`。基类构造时保存 `self.batch_size`（= `B`）和 `self.capacity`（= `B × (1 + stale_steps)`）。`view` 是调度快照，字段见本节末的 `View` 表；`seq` 是 group 的派发序号，每派发一个新 group 加 1。

新增策略时，按以下步骤操作：

1. 继承 `WindowPolicy`，覆写 `max_dispatch(view)` 和/或 `may_collect(view, seq)`。基类的 `max_dispatch` 返回 `max(0, view.capacity - view.in_flight - view.ready - view.pulled)`，`may_collect` 总是返回 `True`。
2. `max_dispatch(view)` 只决定"想派发多少"。返回值还会被 `StalenessGuard.dispatch_budget()` 用 `view.remaining + stale_steps × B - view.untrained` 截断，**策略不能放宽跨度上限**。
3. `may_collect(view, seq)` 决定某个已完成的 group 能否被 collector 收集。它在 `TrajQueue` 的锁内被调用（经 `RolloutSampler._will_collect()`），因此不能执行网络或磁盘 I/O、sleep 以及其他耗时计算，也不能获取 `StalenessGuard` 的锁或修改传入的数据。
4. 使用 `@register_sliding_window_strategy("your-name")` 装饰策略类完成注册，例如 `@register_sliding_window_strategy("latency-aware")`。`create_strategy()` 按 `fully_async.sliding_window` 的名字直接实例化策略类。模块放到 [coda/custom/](../../coda/custom/) 下即会被自动 import，详见[自定义扩展](./custom-extensions.md)。
5. 在 `conf/default.yaml` 的注释中补充新的可选值，并在 `tests/ut/controller/test_sliding_window_strategy.py` 中补充单元测试。

`View` 是传给策略的只读快照：

| 字段 | 含义 |
| --- | --- |
| `capacity` | 总容量 `B × (1 + stale_steps)` |
| `remaining` | 当前 step 剩余的训练位置；step 开始时为 `B`，每取走一个 group 减 1 |
| `in_flight` | 已派发、尚未收集的 group 数 |
| `ready` | 已收集、尚未被 trainer 取走的 group 数 |
| `pulled` | 已被 trainer 取走、尚未训练完的 group 数 |
| `untrained` | `in_flight + ready` |
| `min_uncollected_seq` | 最老的未收集 group 的序号；没有时为 `None` |
| `next_seq` | 下一个新 group 将拿到的序号 |

## 2. 最小示例

以下是一个最小化的容量控制策略示例：

```python
@register_sliding_window_strategy("fixed-capacity")
class FixedCapacityPolicy(WindowPolicy):
    def max_dispatch(self, view: View) -> int:
        return max(0, self.batch_size - view.in_flight - view.ready - view.pulled)
```

## 3. 配置启用

注册后在全异步配置中按注册名引用即可：

```yaml
fully_async:
  enable: true
  sliding_window: fixed-capacity   # ← @register_sliding_window_strategy 的注册名
  stale_steps: 1
```
