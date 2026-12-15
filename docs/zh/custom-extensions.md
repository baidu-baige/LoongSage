# 自定义扩展

LoongSage 的扩展点都是"注册表 + 配置驱动"：实现里加一个 `@register_*` 装饰器，配置里按注册名引用。装饰器只在模块被 import 时才执行，所以框架必须先发现你的模块。

[coda/custom/](../../coda/custom/) 下的 Python 文件会被静态扫描。把装饰器写在模块顶层的函数或类上，使用原始装饰器名和字符串字面量作为第一个位置参数。

```
coda/custom/
├── my_reward.py        # @register_reward("my-reward")
├── my_agent.py         # @register_agent("my-agent")
├── my_advantage.py     # @register_advantage("my-adv")
└── my_project/         # 子包同样会被扫描
    ├── __init__.py
    └── sandbox.py      # @register_sandbox("my-sandbox")
```

不需要在任何地方手动 import 自己的模块，也不需要改框架代码。

## 1. 按需加载

每个进程首次需要发现扩展时，用 AST 建立并缓存 `(kind, name) → module` 索引。去掉装饰器名的 `register_` 前缀就得到注册表的 kind。新增注册表时请保持这个约定，例如 `register_reward = Registry("reward").register`。修改扩展文件后请重启进程。

- `get()` 优先返回已注册对象。查找 `get_reward_class("countdown")` 只会选择 countdown 的 reward 模块，同名 agent 和预处理器分别按需加载。
- `in`、`keys()` 和 `len()` 包含静态发现的名字，不执行扩展代码。`registered_keys()` 只返回已完成注册的名字。
- Python 仍会执行父包的 `__init__.py` 和模块的依赖。请保持包初始化轻量，把不同组件分文件，后端依赖留到实际使用时再导入。

## 2. 错误与动态注册

找不到名字时直接抛出 `KeyError`，不会全量加载。静态发现不保证依赖可用，目标模块导入失败时会保留原始异常链。同一注册表内的重复声明会在解析该名字时报告。语法错误的文件会记录警告并跳过。

别名装饰器、动态名称和直接调用 `.register()` 需要在使用该注册表的每个进程里显式导入对应模块。单独执行 `import coda.custom` 不再触发注册。

## 3. 与内建目录的关系

reward、agent、sandbox、algorithms 这四个内建包各自也会扫描本包，所以把实现放到 [coda/reward/functions/](../../coda/reward/functions/)、[coda/agentflow/agent/](../../coda/agentflow/agent/)、[coda/agentflow/sandbox/](../../coda/agentflow/sandbox/)、[coda/algorithms/](../../coda/algorithms/) 下同样会被发现 —— 内置实现就放在那里，阅读时可作参考。

新增自己的扩展推荐统一用 `coda/custom/`：一个目录覆盖全部扩展点，且不与框架代码混在一起。
