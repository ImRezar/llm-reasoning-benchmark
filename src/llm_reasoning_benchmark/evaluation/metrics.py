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

from decimal import Decimal, InvalidOperation
from ..answer_types import NUMERIC_DATASETS

def _normalize_f1_value(
    value: object,
    dataset: str | None,
) -> str:
    """
    Normalize values for the secondary token-level F1 metric.

    Numeric datasets are normalized numerically so that values such as
    40, 40.0, and 040.000 compare consistently.

    Non-numeric datasets retain normalized textual tokens.
    """

    text = str(
        value
        if value is not None
        else ""
    ).strip()

    if dataset in NUMERIC_DATASETS:
        normalized = (
            text
            .replace(",", "")
            .strip()
        )

        try:
            numeric = Decimal(
                normalized
            )

            # Fixed-point representation removes
            # insignificant trailing zeros.
            normalized_numeric = format(
                numeric,
                "f",
            )

            if "." in normalized_numeric:
                normalized_numeric = (
                    normalized_numeric
                    .rstrip("0")
                    .rstrip(".")
                )

            if normalized_numeric in {
                "-0",
                "",
            }:
                normalized_numeric = "0"

            return normalized_numeric

        except (
            InvalidOperation,
            ValueError,
        ):
            pass

    text = text.casefold()

    text = re.sub(
        r"[^\w\s.-]",
        " ",
        text,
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

    For numeric datasets, numerical normalization is applied before
    tokenization so equivalent numeric representations such as
    "40" and "40.0" receive identical scores.
    """

    if experiment.num_examples == 0:
        return 0.0

    scores: list[float] = []

    for example in experiment.examples:

        gold_text = _normalize_f1_value(
            example.question.answer,
            example.question.dataset,
        )

        prediction_text = _normalize_f1_value(
            example.generation.parsed_answer,
            example.question.dataset,
        )

        gold = gold_text.split()
        prediction = prediction_text.split()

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