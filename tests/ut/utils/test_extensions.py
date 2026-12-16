"""Regression tests for process-local discovery and lazy imports."""

import ast
import importlib
import subprocess
import sys
import textwrap
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from coda.utils import registry as registry_module
from coda.utils.registry import Registry


def test_registry_decorator_naming_contract():
    # Check new registry definitions too, without importing any backend.
    root = Path(registry_module.__file__).parents[1]
    for path in root.rglob("*.py"):
        if "custom" in path.relative_to(root).parts:
            continue
        bindings = {
            node.targets[0].id: node.value
            for node in ast.parse(path.read_bytes(), filename=str(path)).body
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
        }
        for variable, value in bindings.items():
            if not isinstance(value, ast.Call) or ast.unparse(value.func) != "Registry":
                continue
            kind = ast.literal_eval(value.args[0])
            decorator = f"register_{kind}"
            assert decorator in bindings, path
            assert ast.unparse(bindings[decorator]) == f"{variable}.register", path


@pytest.fixture
def custom(tmp_path, monkeypatch):
    import coda.custom

    monkeypatch.setattr(registry_module, "_CUSTOM_ROOT", tmp_path)
    monkeypatch.setattr(coda.custom, "__path__", [str(tmp_path)])
    registry = Registry("sample")
    monkeypatch.setattr(coda.custom, "register_sample", registry.register, raising=False)
    registry_module._build_custom_index.cache_clear()
    yield tmp_path, registry
    registry_module._build_custom_index.cache_clear()
    for path in tmp_path.glob("*.py"):
        sys.modules.pop(f"coda.custom.{path.stem}", None)
        vars(coda.custom).pop(path.stem, None)


def test_discovery_and_concurrent_resolution(custom):
    root, registry = custom
    (root / "good.py").write_text(
        'from coda.custom import register_sample\n@register_sample("x")\nasync def f(): pass\n'
    )
    (root / "other.py").write_text('raise AssertionError\n@register_other("x")\nclass Other: pass\n')
    (root / "broken.py").write_text("invalid syntax")
    assert "x" in registry
    assert registry.keys() == ["x"]
    assert len(registry) == 1
    assert registry.registered_keys() == []
    with pytest.raises(KeyError, match="Available: .*x"):
        registry.get("typo")
    assert "coda.custom.good" not in sys.modules
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(registry.get, ["x"] * 12))
    assert all(obj is results[0] for obj in results)
    assert registry.registered_keys() == registry.keys() == ["x"]


def test_failed_import_preserves_original_exception(custom):
    root, registry = custom
    (root / "bad.py").write_text(
        'from coda.custom import register_sample\n@register_sample("x")\nclass X: pass\n'
        'raise ImportError("missing dependency")\n'
    )
    with pytest.raises(RuntimeError, match="coda.custom.bad") as error:
        registry.get("x")
    assert isinstance(error.value.__cause__, ImportError)
    assert str(error.value.__cause__) == "missing dependency"


def test_duplicates_and_missing_registration(custom):
    root, registry = custom
    for name in ("first", "second"):
        (root / f"{name}.py").write_text('@register_sample("x")\nclass X: pass\n')
    (root / "missing.py").write_text(
        'def register_sample(name): return lambda cls: cls\n@register_sample("y")\nclass Y: pass\n'
    )
    with pytest.raises(ValueError, match="first.*second"):
        registry.get("x")
    with pytest.raises(RuntimeError, match="did not register"):
        registry.get("y")


def test_dynamic_registrations_require_explicit_import(custom):
    root, registry = custom
    (root / "dynamic.py").write_text(
        'from coda.custom import register_sample\nname = "dynamic"\n@register_sample(name)\nclass D: pass\n'
    )
    with pytest.raises(KeyError):
        registry.get("dynamic")
    assert "coda.custom.dynamic" not in sys.modules
    importlib.import_module("coda.custom.dynamic")
    assert registry.get("dynamic").__name__ == "D"


@pytest.mark.parametrize("lookup, expected", [
    ("from coda.data_factory import get_data_pre_processor as get", "countdown.pre_process"),
    ("from coda.reward import get_reward_class as get", "rlcd2.reward"),
    ("from coda.agentflow.agent import get_agent_class as get", "rlcd2.reward"),
    ("from coda.algorithms.registry import get_advantage as get", "rlcd2.advantage"),
])
def test_custom_import_isolation(lookup, expected):
    pytest.importorskip("torch")
    code = f"""
        import sys
        import coda.custom
        assert not any(m.startswith("coda.custom.") for m in sys.modules)
        {lookup}
        before = set(sys.modules)
        obj = get("{expected.split('.')[0]}")
        assert obj.__module__ == "coda.custom.{expected}"
        loaded = set(sys.modules) - before
        assert not {{m.split('.')[0] for m in loaded}} & {{"sglang", "megatron", "vllm"}}
        from coda.utils.registry import _build_custom_index
        providers = {{m for modules in _build_custom_index().values() for m in modules}}
        assert providers & set(sys.modules) == {{"coda.custom.{expected}"}}
    """
    subprocess.run([sys.executable, "-c", textwrap.dedent(code)], check=True)
