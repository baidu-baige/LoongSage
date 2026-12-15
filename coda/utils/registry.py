"""Generic named registry for pluggable components.

Provides a `Registry` class that any subsystem can instantiate to create its own isolated namespace of named
callables (or other objects).

Typical usage::

    # In the subsystem module
    from coda.utils.registry import Registry

    MY_REGISTRY = Registry("my_component")

    @MY_REGISTRY.register("foo")
    def foo_impl(...):
        ...

    # At call site
    fn = MY_REGISTRY.get("foo")
"""
from __future__ import annotations

import ast
import importlib
import logging
from collections import defaultdict
from collections.abc import Iterator, Mapping
from functools import cache
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable

_CUSTOM_ROOT = Path(__file__).resolve().parents[1] / "custom"
logger = logging.getLogger(__name__)


def _iter_custom_modules() -> Iterator[tuple[str, Path]]:
    for path in sorted(_CUSTOM_ROOT.rglob("*.py")):
        parts = path.relative_to(_CUSTOM_ROOT).with_suffix("").parts
        if not all(part.isidentifier() for part in parts):
            continue
        if parts[-1] == "__init__":
            parts = parts[:-1]
        if parts:
            yield ".".join(("coda", "custom", *parts)), path


@cache
def _build_custom_index() -> Mapping[tuple[str, str], tuple[str, ...]]:
    """Map (registry kind, literal name) to declaring modules, once per process."""
    index = defaultdict(list)
    for module, path in _iter_custom_modules():
        try:
            tree = ast.parse(path.read_bytes(), filename=str(path))
        except (OSError, SyntaxError, ValueError) as exc:
            logger.warning("Cannot index custom module %s: %s", module, exc)
            continue

        for node in tree.body:
            if not isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for call in node.decorator_list:
                if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
                    continue
                if not call.func.id.startswith("register_") or not call.args:
                    continue
                arg = call.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    kind = call.func.id.removeprefix("register_")
                    index[kind, arg.value].append(module)

    return MappingProxyType({key: tuple(modules) for key, modules in index.items()})


def _load_custom_extension(kind: str, name: str) -> bool:
    """Import only the requested provider. Unknown keys never trigger a scan by import."""
    modules = _build_custom_index().get((kind, name))
    if not modules:
        return False
    if len(modules) > 1:
        raise ValueError(f"Duplicate custom extension [{kind}] '{name}': {modules}")
    module = modules[0]
    try:
        importlib.import_module(module)
    except Exception as exc:
        raise RuntimeError(f"Failed to load [{kind}] '{name}' from {module}: {exc}") from exc
    return True


class Registry:
    """A simple name-to-object registry.

    Each Registry instance maintains its own isolated mapping, so different subsystems do not interfere with each other

    Args:
        name: Registry kind matching the suffix of the register_<kind> decorator.

    Example::
        BUFFER_REPLAY_STRATEGY_REGISTRY = Registry("buffer_replay_strategy")

        register_buffer_replay_strategy = BUFFER_REPLAY_STRATEGY_REGISTRY.register
        get_buffer_replay_strategy = BUFFER_REPLAY_STRATEGY_REGISTRY.get

        @register_buffer_replay_strategy("fifo")
        def fifo(config, step, buffer, num):
            ...

        fn = get_buffer_replay_strategy("fifo")
    """

    def __init__(self, name: str) -> None:
        self._name = name
        self._registry: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(self, name: str) -> Callable:
        """Return a decorator that registers the decorated object under *name*.

        Args:
            name: The lookup key.  Must be unique within this registry.

        Returns:
            A decorator that stores the object and returns it unchanged.

        Raises:
            ValueError: If *name* is already registered.
        """
        def decorator(obj: Any) -> Any:
            if name in self._registry:
                raise ValueError(f"[{self._name}] '{name}' is already registered.")
            self._registry[name] = obj

            return obj

        return decorator

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------

    def get(self, name: str) -> Any:
        """Return the object registered under *name*.

        Args:
            name: The lookup key.

        Returns:
            The registered object.

        Raises:
            KeyError: If *name* is not found.
        """
        if name in self._registry:
            return self._registry[name]

        if not _load_custom_extension(self._name, name):
            raise KeyError(f"[{self._name}] '{name}' is not registered. Available: {self.keys()}")
        if name not in self._registry:
            raise RuntimeError(
                f"[{self._name}] '{name}' was discovered but its module did not register it."
            )
        return self._registry[name]

    def __contains__(self, name: str) -> bool:
        """Check availability without importing extension modules."""
        return name in self._registry or (self._name, name) in _build_custom_index()

    def __len__(self) -> int:
        return len(self.keys())

    def keys(self) -> list[str]:
        """Include discovered names, even if their dependencies are unavailable."""
        custom = (name for kind, name in _build_custom_index() if kind == self._name)
        return list(dict.fromkeys([*self._registry, *custom]))

    def registered_keys(self) -> list[str]:
        """Return only names already registered in this process."""
        return list(self._registry)

    def __repr__(self) -> str:
        return f"Registry(name={self._name!r}, registered={self.registered_keys()})"
