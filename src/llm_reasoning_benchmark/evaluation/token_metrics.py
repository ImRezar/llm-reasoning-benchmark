"""
Token metrics.
"""

from __future__ import annotations

from .evaluation_result import EvaluationResult


def accuracy_per_second(
    result: EvaluationResult,
) -> float:
    """
    Accuracy divided by total runtime.
    """

    if result.runtime_seconds == 0:
        return 0.0

    return (
        result.accuracy
        / result.runtime_seconds
    )