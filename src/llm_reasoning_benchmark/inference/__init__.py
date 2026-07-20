"""
Inference methods.
"""

from .registry import INFERENCE_REGISTRY
from .single import SingleInferenceRunner
from .self_consistency import (
    SelfConsistencyRunner,
    SelfConsistencyAggregator,
)
from .bot_runner import BufferOfThoughtRunner

__all__ = [
    "INFERENCE_REGISTRY",
    "SingleInferenceRunner",
    "SelfConsistencyRunner",
    "SelfConsistencyAggregator",
    "BufferOfThoughtRunner",
]