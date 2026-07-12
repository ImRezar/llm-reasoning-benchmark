"""
Inference methods.
"""

from .registry import INFERENCE_REGISTRY
from .self_consistency import (
    SelfConsistencyAggregator,
    SelfConsistencyRunner,
)
from .single import SingleInferenceRunner

__all__ = [
    "INFERENCE_REGISTRY",
    "SelfConsistencyAggregator",
    "SelfConsistencyRunner",
    "SingleInferenceRunner",
]