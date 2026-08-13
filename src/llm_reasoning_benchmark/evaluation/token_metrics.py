"""
Efficiency-oriented evaluation metrics.
"""

from __future__ import annotations
from .answer_matching import answers_match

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

    All generated output tokens are included, including tokens
    generated for incorrect examples.
    """

    correct_count = sum(
        answers_match(
            example.question.answer,
            example.generation.parsed_answer,
            example.question.dataset,
        )
        for example in experiment.examples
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