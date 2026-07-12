"""
Evaluation metrics.
"""

from __future__ import annotations

from ..experiments import ExperimentResult


def num_correct(
    experiment: ExperimentResult,
) -> int:
    """
    Count correct predictions.
    """

    total = 0

    for example in experiment.examples:

        prediction = example.generation.parsed_answer

        reference = example.question.answer

        if prediction == reference:
            total += 1

    return total


def accuracy(
    experiment: ExperimentResult,
) -> float:
    """
    Exact-match accuracy.
    """

    if experiment.num_examples == 0:
        return 0.0

    return (
        num_correct(experiment)
        / experiment.num_examples
    )


def exact_match(
    experiment: ExperimentResult,
) -> float:

    return accuracy(experiment)


def average_latency(
    experiment: ExperimentResult,
) -> float:

    if experiment.num_examples == 0:
        return 0.0

    return (
        experiment.runtime_seconds
        / experiment.num_examples
    )