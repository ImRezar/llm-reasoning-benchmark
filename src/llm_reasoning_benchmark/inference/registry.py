"""
Inference strategy registry.
"""

from __future__ import annotations

from .self_consistency import SelfConsistencyRunner
from .single import SingleInferenceRunner


INFERENCE_REGISTRY = {
    "single": SingleInferenceRunner,
    "self_consistency": SelfConsistencyRunner,
}