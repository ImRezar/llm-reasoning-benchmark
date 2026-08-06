"""
Efficiency-oriented evaluation metrics.
"""

from __future__ import annotations

from ..experiments import ExperimentResult

from .evaluation_result import EvaluationResult
from .metrics import (
    num_correct,
    total_output_tokens,
)


def accuracy_per_second(
    result: EvaluationResult,
) -> float:
    """
    Compute correct answers per second.

    Despite the historical function name, this is intentionally based
    on the number of correct answers rather than normalized accuracy.

    This makes the metric invariant to benchmark size:
        correct answers / total runtime
    """

    if result.runtime_seconds <= 0:
        return 0.0

    return (
        result.num_correct
        / result.runtime_seconds
    )


def output_tokens_per_correct_answer(
    experiment: ExperimentResult,
) -> float | None:
    """
    Compute total output tokens consumed per correct answer.

    All generated output tokens are included, including tokens spent on
    incorrect answers. This measures the total generation effort needed
    to obtain one correct answer.

    Returns None when:
    - no answers are correct, or
    - output-token accounting is incomplete.
    """

    correct_count = num_correct(
        experiment
    )

    if correct_count == 0:
        return None

    total_tokens = total_output_tokens(
        experiment
    )

    if total_tokens is None:
        return None

    return (
        total_tokens
        / correct_count
    )