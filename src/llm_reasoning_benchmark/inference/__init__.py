"""
Inference methods.
"""

from .self_consistency import (
    SelfConsistencyAggregator,
    SelfConsistencyRunner,
)
from .single import SingleInferenceRunner

__all__ = [
    "SelfConsistencyAggregator",
    "SelfConsistencyRunner",
    "SingleInferenceRunner",
]