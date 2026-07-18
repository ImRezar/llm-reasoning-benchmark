"""
Evaluation metrics.
"""

from __future__ import annotations

from statistics import median

from ..experiments import ExperimentResult


def num_correct(
    experiment: ExperimentResult,
) -> int:
    """
    Count correct predictions.
    """

    return sum(
        example.question.answer
        == example.generation.parsed_answer
        for example in experiment.examples
    )


def num_incorrect(
    experiment: ExperimentResult,
) -> int:
    """
    Count incorrect predictions.
    """

    return (
        experiment.num_examples
        - num_correct(experiment)
    )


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
    """
    Alias for accuracy.
    """

    return accuracy(experiment)


def average_latency(
    experiment: ExperimentResult,
) -> float:
    """
    Compute average latency.
    """

    if experiment.num_examples == 0:
        return 0.0

    return (
        experiment.runtime_seconds
        / experiment.num_examples
    )


def total_input_tokens(
    experiment: ExperimentResult,
) -> int:
    """
    Total prompt tokens.
    """

    return sum(
        example.generation.input_tokens or 0
        for example in experiment.examples
    )


def total_output_tokens(
    experiment: ExperimentResult,
) -> int:
    """
    Total generated tokens.
    """

    return sum(
        example.generation.output_tokens or 0
        for example in experiment.examples
    )


def mean_output_tokens(
    experiment: ExperimentResult,
) -> float:
    """
    Mean generated tokens.
    """

    if experiment.num_examples == 0:
        return 0.0

    return (
        total_output_tokens(experiment)
        / experiment.num_examples
    )


def median_output_tokens(
    experiment: ExperimentResult,
) -> float:
    """
    Median generated tokens.
    """

    if experiment.num_examples == 0:
        return 0.0

    return median(
        example.generation.output_tokens or 0
        for example in experiment.examples
    )