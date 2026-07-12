"""
Evaluation framework.
"""

from .evaluation_result import EvaluationResult
from .metrics import (
    accuracy,
    average_latency,
    exact_match,
    num_correct,
)

__all__ = [
    "EvaluationResult",
    "accuracy",
    "average_latency",
    "exact_match",
    "num_correct",
]