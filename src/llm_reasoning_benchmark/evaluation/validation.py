"""
Evaluation-result validation.
"""

from __future__ import annotations

import math

from .evaluation_result import (
    EvaluationResult,
)


def validate_evaluation_result(
    result: EvaluationResult,
) -> None:
    """
    Validate internal metric consistency.
    """

    if result.num_examples < 0:
        raise ValueError(
            "num_examples cannot be negative."
        )

    if result.num_correct < 0:
        raise ValueError(
            "num_correct cannot be negative."
        )

    if result.num_incorrect < 0:
        raise ValueError(
            "num_incorrect cannot be negative."
        )

    if (
        result.num_correct
        + result.num_incorrect
        != result.num_examples
    ):
        raise ValueError(
            "num_correct + num_incorrect must equal "
            "num_examples."
        )

    if not (
        0.0
        <= result.accuracy
        <= 1.0
    ):
        raise ValueError(
            "accuracy must be between 0 and 1."
        )

    if not (
        0.0
        <= result.exact_match
        <= 1.0
    ):
        raise ValueError(
            "exact_match must be between 0 and 1."
        )

    if not (
        0.0
        <= result.f1
        <= 1.0
    ):
        raise ValueError(
            "f1 must be between 0 and 1."
        )

    if not math.isclose(
        result.accuracy,
        result.exact_match,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise ValueError(
            "accuracy and exact_match must be equal."
        )

    if result.runtime_seconds < 0:
        raise ValueError(
            "runtime_seconds cannot be negative."
        )

    if result.average_latency < 0:
        raise ValueError(
            "average_latency cannot be negative."
        )

    if (
        result.total_input_tokens
        is not None
        and result.total_input_tokens < 0
    ):
        raise ValueError(
            "total_input_tokens cannot be negative."
        )

    if (
        result.total_output_tokens
        is not None
        and result.total_output_tokens < 0
    ):
        raise ValueError(
            "total_output_tokens cannot be negative."
        )

    if (
        result.output_tokens_per_correct_answer
        is not None
        and result.output_tokens_per_correct_answer
        < 0
    ):
        raise ValueError(
            "output_tokens_per_correct_answer "
            "cannot be negative."
        )

    if (
        result.pass_at_k
        is not None
        and not (
            0.0
            <= result.pass_at_k
            <= 1.0
        )
    ):
        raise ValueError(
            "pass_at_k must be between 0 and 1."
        )