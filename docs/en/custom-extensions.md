# Custom Extensions

Every LoongSage extension point is **registry- and config-driven**: add a `@register_*` decorator to your implementation and reference it by its registered name from configuration. A decorator only runs when its module is imported, so the framework has to discover your module first.

LoongSage scans Python files under [coda/custom/](../../coda/custom/) without executing them. Decorate a top-level function or class with the original decorator name and a string literal as its first positional argument.

```
coda/custom/
├── my_reward.py        # @register_reward("my-reward")
├── my_agent.py         # @register_agent("my-agent")
├── my_advantage.py     # @register_advantage("my-adv")
└── my_project/         # sub-packages are scanned too
    ├── __init__.py
    └── sandbox.py      # @register_sandbox("my-sandbox")
```

You never have to import your own module by hand, and you never have to touch framework code.

## 1. On-demand loading

Each process parses and caches an AST index of `(kind, name) → module` on first discovery. The decorator name without `register_` must match the registry kind. Follow this convention when adding a registry, e.g. `register_reward = Registry("reward").register`. Restart the process after editing extensions.

- `get()` returns an existing registration first. Resolving `get_reward_class("countdown")` selects only the reward provider. The agent and pre-processor with that name load independently.
- Membership tests, `keys()` and `len()` include discovered names without executing extensions. Use `registered_keys()` for completed registrations.
- Python still runs parent package initializers and module dependencies. Keep initializers lightweight, separate components into files and import backend dependencies at the point of use.

## 2. Errors and dynamic registration

Unknown names raise `KeyError` without importing unrelated modules. Discovery does not validate dependencies. Failed imports preserve the original exception chain. Duplicate declarations in one registry are reported when resolving that name. Files with syntax errors produce a warning and are skipped.

For aliased decorators, computed names or direct `.register()` calls, explicitly import the provider in each process that uses it. Importing `coda.custom` alone no longer triggers registration.

## 3. Relationship to the Built-in Directories

The reward, agent, sandbox, and algorithms packages each also scan themselves, so an implementation placed in [coda/reward/functions/](../../coda/reward/functions/), [coda/agentflow/agent/](../../coda/agentflow/agent/), [coda/agentflow/sandbox/](../../coda/agentflow/sandbox/), or [coda/algorithms/](../../coda/algorithms/) is discovered as well — that is where the built-in implementations live, and they are worth reading as references.

For your own extensions, prefer `coda/custom/`: one directory covers every extension point and keeps your code out of the framework tree.
