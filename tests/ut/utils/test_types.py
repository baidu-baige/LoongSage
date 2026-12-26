"""Unit tests for ``coda.utils.types.convert_overrides``.

Run: python -m pytest tests/ut/utils/test_types.py -v
"""

from enum import Enum
from typing import Optional

import torch

from coda.utils.types import convert_overrides


class _DummyBackend(Enum):
    flash = 1
    fused = 2


class TestConvertOverrides:
    def test_optional_enum_and_union_none_enum(self):
        hints = {
            "opt_backend": Optional[_DummyBackend],
            "pipe_backend": _DummyBackend | None,
            "rev_backend": None | _DummyBackend,
            "plain_backend": _DummyBackend,
        }
        overrides = {
            "opt_backend": "flash",
            "pipe_backend": "fused",
            "rev_backend": "flash",
            "plain_backend": "fused",
        }
        result = convert_overrides(overrides, hints)
        assert result == {
            "opt_backend": _DummyBackend.flash,
            "pipe_backend": _DummyBackend.fused,
            "rev_backend": _DummyBackend.flash,
            "plain_backend": _DummyBackend.fused,
        }

    def test_optional_and_union_torch_dtype(self):
        hints = {
            "opt_dtype": Optional[torch.dtype],
            "pipe_dtype": torch.dtype | None,
            "plain_dtype": torch.dtype,
        }
        overrides = {
            "opt_dtype": "torch.bfloat16",
            "pipe_dtype": "float16",
            "plain_dtype": "torch.float32",
        }
        result = convert_overrides(overrides, hints)
        assert result == {
            "opt_dtype": torch.bfloat16,
            "pipe_dtype": torch.float16,
            "plain_dtype": torch.float32,
        }

    def test_none_values_and_non_optional_unions_preserved(self):
        hints = {
            "opt_backend": _DummyBackend | None,
            "pipe_dtype": torch.dtype | None,
            "multi_union": int | str,
        }
        overrides = {
            "opt_backend": None,
            "pipe_dtype": None,
            "multi_union": "42",
        }
        result = convert_overrides(overrides, hints)
        assert result == {
            "opt_backend": None,
            "pipe_dtype": None,
            "multi_union": "42",
        }
