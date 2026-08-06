"""
Reasoning Return on Compute (RROC).

RROC is a macro-level metric that compares one reasoning method
against one baseline experiment evaluated on the same benchmark.

## Primary metric

Relative Token RROC:

    relative_accuracy_gain
    ----------------------
    relative_compute_increase

where:

    relative_accuracy_gain =
        (method_accuracy - baseline_accuracy)
        -------------------------------------
             baseline_accuracy

and:

    relative_compute_increase =
        (method_output_tokens - baseline_output_tokens)
        ------------------------------------------------
                 baseline_output_tokens

## Secondary metric

Absolute Token RROC:

    accuracy-point gain
    -------------------
    additional output tokens / 100

This reports accuracy percentage points gained per 100 additional
output tokens.

RROC is an experiment-level macro-analysis metric. It is not computed
separately for individual examples.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose

from .evaluation_result import EvaluationResult


@dataclass(slots=True)
class RROCResult:
    """
    Result of comparing a reasoning method with a baseline.
    """

    baseline_accuracy: float
    method_accuracy: float

    baseline_output_tokens: int
    method_output_tokens: int

    accuracy_gain: float
    accuracy_gain_percentage_points: float

    additional_output_tokens: int

    relative_accuracy_gain: float | None
    relative_compute_increase: float | None

    relative_rroc: float | None
    absolute_rroc_per_100_tokens: float | None

    status: str
    notes: list[str]

    def to_dict(self) -> dict[str, object]:
        """
        Return a JSON-serializable representation.
        """

        return {
            "baseline_accuracy": self.baseline_accuracy,
            "method_accuracy": self.method_accuracy,
            "baseline_output_tokens": self.baseline_output_tokens,
            "method_output_tokens": self.method_output_tokens,
            "accuracy_gain": self.accuracy_gain,
            "accuracy_gain_percentage_points": (
                self.accuracy_gain_percentage_points
            ),
            "additional_output_tokens": self.additional_output_tokens,
            "relative_accuracy_gain": self.relative_accuracy_gain,
            "relative_compute_increase": self.relative_compute_increase,
            "relative_rroc": self.relative_rroc,
            "absolute_rroc_per_100_tokens": (
                self.absolute_rroc_per_100_tokens
            ),
            "status": self.status,
            "notes": self.notes,
        }


def _validate_evaluation(
    evaluation: EvaluationResult,
    name: str,
) -> None:
    """
    Validate the EvaluationResult fields required by RROC.
    """

    if evaluation.num_examples <= 0:
        raise ValueError(
            f"{name} evaluation has no examples."
        )

    if not 0.0 <= evaluation.accuracy <= 1.0:
        raise ValueError(
            f"{name} accuracy must be between 0 and 1. "
            f"Received {evaluation.accuracy!r}."
        )

    # total_output_tokens is int | None -- None means token accounting
    # was incomplete for that experiment (see metrics.py). Comparing
    # None < 0 raises TypeError rather than failing informatively, so
    # this must be checked explicitly before the numeric comparison.
    if evaluation.total_output_tokens is None:
        raise ValueError(
            f"{name} total_output_tokens is None (incomplete "
            "output-token accounting). RROC requires complete "
            "output-token counts for both the baseline and the "
            "method being compared."
        )

    if evaluation.total_output_tokens < 0:
        raise ValueError(
            f"{name} total_output_tokens cannot be negative. "
            f"Received "
            f"{evaluation.total_output_tokens!r}."
        )


def _determine_status(
    accuracy_gain: float,
    additional_output_tokens: int,
) -> tuple[str, list[str]]:
    """
    Describe the method's performance-compute relationship.
    """

    same_accuracy = isclose(
        accuracy_gain,
        0.0,
        abs_tol=1e-12,
    )

    if additional_output_tokens < 0:

        if accuracy_gain > 0:
            return (
                "dominates_baseline",
                [
                    "The method achieved higher accuracy "
                    "while using fewer output tokens."
                ],
            )

        if same_accuracy:
            return (
                "compute_saving_tie",
                [
                    "The method matched baseline accuracy "
                    "while using fewer output tokens."
                ],
            )

        return (
            "lower_compute_lower_accuracy",
            [
                "The method used fewer output tokens "
                "but also lost accuracy."
            ],
        )

    if additional_output_tokens == 0:

        if accuracy_gain > 0:
            return (
                "accuracy_gain_no_extra_compute",
                [
                    "The method improved accuracy without "
                    "increasing output-token usage."
                ],
            )

        if same_accuracy:
            return (
                "equivalent",
                [
                    "The method and baseline had equal "
                    "accuracy and output-token usage."
                ],
            )

        return (
            "accuracy_regression_no_compute_change",
            [
                "The method lost accuracy without "
                "changing output-token usage."
            ],
        )

    if accuracy_gain > 0:
        return (
            "efficient_gain",
            [],
        )

    if same_accuracy:
        return (
            "no_accuracy_gain",
            [
                "The method used additional output tokens "
                "but did not improve accuracy."
            ],
        )

    return (
        "inefficient_regression",
        [
            "The method used additional output tokens "
            "and reduced accuracy."
        ],
    )


def compute_rroc(
    baseline: EvaluationResult,
    method: EvaluationResult,
) -> RROCResult:
    """
    Compute RROC for a reasoning method relative to a baseline.

    Both evaluations must contain the same number of examples.
    The caller must ensure that they used the same model, benchmark
    questions, dataset, and evaluation protocol.
    """

    _validate_evaluation(
        baseline,
        "Baseline",
    )

    _validate_evaluation(
        method,
        "Method",
    )

    if (
        baseline.num_examples
        != method.num_examples
    ):
        raise ValueError(
            "RROC requires the baseline and method "
            "to have the same number of examples. "
            f"Baseline: {baseline.num_examples}; "
            f"method: {method.num_examples}."
        )

    baseline_accuracy = baseline.accuracy
    method_accuracy = method.accuracy

    baseline_tokens = (
        baseline.total_output_tokens
    )

    method_tokens = (
        method.total_output_tokens
    )

    accuracy_gain = (
        method_accuracy
        - baseline_accuracy
    )

    accuracy_gain_percentage_points = (
        accuracy_gain * 100.0
    )

    additional_output_tokens = (
        method_tokens
        - baseline_tokens
    )

    relative_accuracy_gain: float | None

    if baseline_accuracy > 0.0:
        relative_accuracy_gain = (
            accuracy_gain
            / baseline_accuracy
        )
    else:
        relative_accuracy_gain = None

    relative_compute_increase: float | None

    if baseline_tokens > 0:
        relative_compute_increase = (
            additional_output_tokens
            / baseline_tokens
        )
    else:
        relative_compute_increase = None

    relative_rroc: float | None

    if (
        relative_accuracy_gain is not None
        and relative_compute_increase is not None
        and not isclose(
            relative_compute_increase,
            0.0,
            abs_tol=1e-12,
        )
    ):
        relative_rroc = (
            relative_accuracy_gain
            / relative_compute_increase
        )
    else:
        relative_rroc = None

    absolute_rroc_per_100_tokens: float | None

    if additional_output_tokens > 0:
        absolute_rroc_per_100_tokens = (
            accuracy_gain_percentage_points
            / additional_output_tokens
            * 100.0
        )
    else:
        absolute_rroc_per_100_tokens = None

    status, status_notes = _determine_status(
        accuracy_gain,
        additional_output_tokens,
    )

    notes = list(status_notes)

    if baseline_accuracy == 0.0:
        notes.append(
            "Relative accuracy gain is undefined because "
            "baseline accuracy is zero."
        )

    if baseline_tokens == 0:
        notes.append(
            "Relative compute increase and relative RROC "
            "are undefined because baseline output-token "
            "usage is zero."
        )

    if additional_output_tokens <= 0:
        notes.append(
            "Absolute RROC per 100 additional tokens is "
            "undefined because the method did not use "
            "additional output tokens."
        )

    return RROCResult(
        baseline_accuracy=baseline_accuracy,
        method_accuracy=method_accuracy,
        baseline_output_tokens=baseline_tokens,
        method_output_tokens=method_tokens,
        accuracy_gain=accuracy_gain,
        accuracy_gain_percentage_points=(
            accuracy_gain_percentage_points
        ),
        additional_output_tokens=(
            additional_output_tokens
        ),
        relative_accuracy_gain=(
            relative_accuracy_gain
        ),
        relative_compute_increase=(
            relative_compute_increase
        ),
        relative_rroc=relative_rroc,
        absolute_rroc_per_100_tokens=(
            absolute_rroc_per_100_tokens
        ),
        status=status,
        notes=notes,
    )


__all__ = [
    "RROCResult",
    "compute_rroc",
]
