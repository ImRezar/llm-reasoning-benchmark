"""
Pass@k metric.
"""

from __future__ import annotations

from statistics import mean

import pytest

from ..experiments import ExperimentResult


def pass_at_k(
    correctness: list[bool],
    k: int,
) -> float:
    """
    Compute the unbiased pass@k estimator.

    The input must contain multiple generated samples for one question.

    Parameters
    ----------
    correctness:
        One Boolean value for each generated sample of the same
        question.

    k:
        Number of samples considered.

    Returns
    -------
    float
        Estimated probability that at least one of k samples is
        correct.
    """

    n = len(correctness)

    if n == 0:
        raise ValueError(
            "correctness must contain at least one sample."
        )

    if k <= 0:
        raise ValueError(
            "k must be greater than zero."
        )

    if k > n:
        raise ValueError(
            "k cannot exceed the number of samples."
        )

    c = sum(correctness)

    if c == 0:
        return 0.0

    if n - c < k:
        return 1.0

    product = 1.0

    for value in range(
        n - c + 1,
        n + 1,
    ):
        product *= (
            1.0
            - k / value
        )

    return 1.0 - product


def mean_pass_at_k(
    experiment: ExperimentResult,
    k: int = 1,
) -> float | None:
    """
    Compute pass@k averaged across every question in the experiment.

    Only meaningful for inference strategies that generate multiple
    samples per question and record each sample's correctness --
    currently just self-consistency, via
    generation.metadata["self_consistency_sample_correct"]. Examples
    without this metadata (single-generation strategies like CoT,
    Plan-and-Solve, Chain-of-Draft, Buffer-of-Thought, or missing
    data) are skipped rather than treated as an error, since pass@k
    is meaningless for a single-answer method by design.

    Returns None if no question in the experiment has usable
    per-sample correctness data (e.g. calling this on a non-self-
    consistency experiment).
    """

    per_question_scores: list[float] = []

    for example in experiment.examples:

        metadata = example.generation.metadata or {}

        sample_correct = metadata.get(
            "self_consistency_sample_correct"
        )

        if not sample_correct:
            continue

        per_question_scores.append(
            pass_at_k(sample_correct, k)
        )

    if not per_question_scores:
        return None

    return mean(per_question_scores)

def test_pass_at_k_invalid_k():
    with pytest.raises(ValueError):
        pass_at_k(
            [True, False],
            0,
        )