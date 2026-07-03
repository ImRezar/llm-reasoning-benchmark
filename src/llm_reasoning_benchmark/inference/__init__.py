"""
Inference methods.
"""

from .self_consistency import SelfConsistencyAggregator
from .single import SingleInferenceRunner

__all__ = [
    "SelfConsistencyAggregator",
    "SingleInferenceRunner",
]