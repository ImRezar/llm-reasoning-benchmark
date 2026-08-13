"""
Core evaluation metrics.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from statistics import mean, median

from ..experiments import ExperimentResult
from .answer_matching import answers_match

def _normalize_for_f1(
    value: object,
) -> str:
    """
    Normalize an answer before token-level F1 calculation.
    """

    text = str(
        value
        if value is not None
        else ""
    ).strip().lower()

    text = text.translate(
        str.maketrans(
            "",
            "",
            string.punctuation,
        )
    )

    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text.strip()


def num_correct(
    experiment: ExperimentResult,
) -> int:
    """
    Count correct predictions using dataset-aware answer comparison.
    """

    return sum(
        answers_match(
            example.question.answer,
            example.generation.parsed_answer,
            example.question.dataset,
        )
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
    Compute exact-match accuracy.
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
    Alias for exact-match accuracy.
    """

    return accuracy(experiment)


def f1_score(
    experiment: ExperimentResult,
) -> float:
    """
    Compute macro-averaged token-level F1.

    F1 is a secondary diagnostic metric. Exact-match accuracy remains
    the primary correctness metric for this benchmark.
    """

    if experiment.num_examples == 0:
        return 0.0

    scores: list[float] = []

    for example in experiment.examples:

        gold = _normalize_for_f1(
            example.question.answer
        ).split()

        prediction = _normalize_for_f1(
            example.generation.parsed_answer
        ).split()

        if not gold and not prediction:
            scores.append(1.0)
            continue

        if not gold or not prediction:
            scores.append(0.0)
            continue

        overlap = sum(
            (
                Counter(gold)
                &
                Counter(prediction)
            ).values()
        )

        if overlap == 0:
            scores.append(0.0)
            continue

        precision = (
            overlap
            / len(prediction)
        )

        recall = (
            overlap
            / len(gold)
        )

        scores.append(
            2.0
            * precision
            * recall
            / (precision + recall)
        )

    return mean(scores)


def average_latency(
    experiment: ExperimentResult,
) -> float:
    """
    Compute mean per-example generation latency.

    Per-generation latency is preferred. If no per-example latency is
    available, fall back to total experiment runtime divided by the
    number of examples.
    """

    if experiment.num_examples == 0:
        return 0.0

    observed_latencies = [
        example.generation.latency
        for example in experiment.examples
        if example.generation.latency is not None
    ]

    if observed_latencies:
        return mean(observed_latencies)

    if experiment.runtime_seconds <= 0:
        return 0.0

    return (
        experiment.runtime_seconds
        / experiment.num_examples
    )


def total_input_tokens(
    experiment: ExperimentResult,
) -> int | None:
    """
    Compute total input tokens.

    Returns None when token accounting is incomplete.
    """

    values = [
        example.generation.input_tokens
        for example in experiment.examples
    ]

    if any(
        value is None
        for value in values
    ):
        return None

    return sum(values)


def total_output_tokens(
    experiment: ExperimentResult,
) -> int | None:
    """
    Compute total output tokens.

    Returns None when token accounting is incomplete.
    """

    values = [
        example.generation.output_tokens
        for example in experiment.examples
    ]

    if any(
        value is None
        for value in values
    ):
        return None

    return sum(values)


def mean_output_tokens(
    experiment: ExperimentResult,
) -> float | None:
    """
    Compute mean output tokens per example.

    Returns None when token accounting is incomplete.
    """

    if experiment.num_examples == 0:
        return 0.0

    total = total_output_tokens(
        experiment
    )

    if total is None:
        return None

    return (
        total
        / experiment.num_examples
    )


def median_output_tokens(
    experiment: ExperimentResult,
) -> float | None:
    """
    Compute median output tokens per example.

    Returns None when token accounting is incomplete.
    """

    if experiment.num_examples == 0:
        return 0.0

    values = [
        example.generation.output_tokens
        for example in experiment.examples
    ]

    if any(
        value is None
        for value in values
    ):
        return None

    return median(values)