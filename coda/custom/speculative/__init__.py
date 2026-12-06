"""Speculative decoding extension package.

P1 registers the rollout-side extension; P2 (#105) will add the training-side
extension in ``train.py``.
"""

from . import rollout as _rollout  # noqa: F401
from . import train as _train  # noqa: F401
