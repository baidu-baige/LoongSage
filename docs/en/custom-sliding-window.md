# Custom Sliding Window Strategy Development Guide

This document explains how to add a sliding window strategy for fully async mode, controlling the pace at which prompt groups are dispatched and collected. Strategies are likewise **"registry + config-driven"**: inherit the base class, add a decorator, and it can be referenced via `fully_async.sliding_window`. For the semantics, trade-offs and applicable scenarios of the three built-in strategies (`no-window` / `window-gated` / `windowed-fifo`), see Section 3 of [Fully Async Mode](./fully-async-mode.md).

## 1. Development Steps

The strategy implementations live in the `WindowPolicy` section of [rollout_sampler.py](../../coda/controller/rollout_sampler.py). A policy itself is stateless: the dispatch budget, sequence numbers, train-by versions and group states are all maintained by `StalenessGuard`.

Below, `B` denotes `data_sources[0].num_prompts_per_step`, and `stale_steps` refers to `fully_async.stale_steps`. The base class's constructor stores `self.batch_size` (= `B`) and `self.capacity` (= `B × (1 + stale_steps)`). `view` is a scheduling snapshot whose fields are listed in the `View` table at the end of this section; `seq` is a group's dispatch sequence number, increased by 1 for each newly dispatched group.

To add a new strategy, follow these steps:

1. Inherit from `WindowPolicy` and override `max_dispatch(view)` and/or `may_collect(view, seq)`. The base `max_dispatch` returns `max(0, view.capacity - view.in_flight - view.ready - view.pulled)`, and the base `may_collect` always returns `True`.
2. `max_dispatch(view)` only decides "how much to dispatch". The return value is further capped by `StalenessGuard.dispatch_budget()` at `view.remaining + stale_steps × B - view.untrained`; **a policy cannot relax the span bound**.
3. `may_collect(view, seq)` decides whether a completed group may be collected by the collector. It is called under `TrajQueue`'s lock (through `RolloutSampler._will_collect()`), so it must not perform network or disk I/O, sleep, or other time-consuming computation, nor acquire the `StalenessGuard` lock or modify the incoming data.
4. Register the strategy class by decorating it with `@register_sliding_window_strategy("your-name")`, e.g., `@register_sliding_window_strategy("latency-aware")`. `create_strategy()` instantiates the policy class directly by the `fully_async.sliding_window` name. Place the module in [coda/custom/](../../coda/custom/) so it is imported automatically, see [Custom Extensions](./custom-extensions.md).
5. Add the new option to the comments in `conf/default.yaml`, and add unit tests to `tests/ut/controller/test_sliding_window_strategy.py`.

`View` is the read-only snapshot passed to the policy:

| Field | Meaning |
| --- | --- |
| `capacity` | Total capacity `B × (1 + stale_steps)` |
| `remaining` | Training slots left in the current step; `B` at the start of a step, minus 1 per group taken |
| `in_flight` | Groups dispatched but not yet collected |
| `ready` | Groups collected but not yet taken by the trainer |
| `pulled` | Groups taken by the trainer but not yet trained |
| `untrained` | `in_flight + ready` |
| `min_uncollected_seq` | Sequence number of the oldest uncollected group; `None` if there is none |
| `next_seq` | Sequence number the next new group will get |

## 2. Minimal Example

Below is a minimal capacity-control strategy example:

```python
@register_sliding_window_strategy("fixed-capacity")
class FixedCapacityPolicy(WindowPolicy):
    def max_dispatch(self, view: View) -> int:
        return max(0, self.batch_size - view.in_flight - view.ready - view.pulled)
```

## 3. Config Enablement

Once registered, reference it by name in the fully-async configuration:

```yaml
fully_async:
  enable: true
  sliding_window: fixed-capacity   # ← the @register_sliding_window_strategy registered name
  stale_steps: 1
```
