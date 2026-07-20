"""
Inference strategy registry.
"""

from __future__ import annotations

from .single import SingleInferenceRunner
from .self_consistency import SelfConsistencyRunner
from .bot_runner import BufferOfThoughtRunner


INFERENCE_REGISTRY = {
    "single": SingleInferenceRunner,
    "self_consistency": SelfConsistencyRunner,
    "buffer_of_thought": BufferOfThoughtRunner,
}