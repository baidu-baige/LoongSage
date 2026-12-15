"""Single drop-in directory for user extensions.

Place a Python module in this directory or one of its subpackages.
Decorate a top-level function or class with the original ``@register_*``
decorator and a string literal as its first positional argument::

    my_reward.py        ->  @register_reward("my_reward")
    my_agent.py         ->  @register_agent("my_agent")
    my_advantage.py     ->  @register_advantage("my_adv")
    my_filter.py        ->  @register_data_filter("my_filter")
    countdown/agent.py  ->  @register_agent("countdown")

Use the registered name in your configuration. Each process discovers
extensions by parsing the source files without executing them. On a lookup
miss, ``Registry.get()`` imports the module matching the registry kind and
name.
"""
