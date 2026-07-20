"""
Token metrics.
"""

from __future__ import annotations

from .evaluation_result import EvaluationResult


def accuracy_per_second(
    result: EvaluationResult,
) -> float:

    if result.runtime_seconds == 0:
        return 0.0

    return (
        result.accuracy
        / result.runtime_seconds
    )


def output_tokens_per_correct_answer(
    experiment,
) -> float:

    correct = [
        example.generation.output_tokens or 0
        for example in experiment.examples
        if (
            example.question.answer
            == example.generation.parsed_answer
        )
    ]

    if not correct:
        return 0.0

    return sum(correct) / len(correct)