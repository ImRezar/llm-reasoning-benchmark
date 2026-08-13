"""
Canonical answer comparison utilities.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation

from ..answer_types import (
    MULTIPLE_CHOICE_DATASETS,
    NUMERIC_DATASETS,
    TRUE_FALSE_UNKNOWN_DATASETS,
    YES_NO_DATASETS,
)


def _normalize_text(
    value: object,
) -> str:
    """
    Normalize non-numeric answers for comparison.
    """

    return (
        str(value)
        .strip()
        .casefold()
    )


def _normalize_numeric(
    value: object,
) -> Decimal | None:
    """
    Convert a numeric answer to Decimal.

    Handles integers, floats, numeric strings, and comma-grouped
    numeric strings.
    """

    if value is None:
        return None

    if isinstance(value, bool):
        return None

    if isinstance(
        value,
        (int, float, Decimal),
    ):
        try:
            return Decimal(str(value))
        except InvalidOperation:
            return None

    text = str(value).strip()

    if not text:
        return None

    text = text.replace(
        ",",
        "",
    )

    try:
        return Decimal(text)
    except InvalidOperation:
        return None


def answers_match(
    gold: object,
    predicted: object,
    dataset: str | None = None,
) -> bool:
    """
    Compare a gold answer and predicted answer using the answer
    semantics of the dataset.

    Numeric datasets are compared numerically, allowing values such
    as 40 and "40" to match.

    Categorical answers are compared after whitespace/case
    normalization.
    """

    if gold is None or predicted is None:
        return (
            gold is None
            and predicted is None
        )

    dataset_name = (
        (dataset or "")
        .strip()
        .lower()
    )

    if dataset_name in NUMERIC_DATASETS:
        gold_numeric = _normalize_numeric(gold)
        predicted_numeric = _normalize_numeric(
            predicted
        )

        if (
            gold_numeric is not None
            and predicted_numeric is not None
        ):
            return (
                gold_numeric
                == predicted_numeric
            )

    return (
        _normalize_text(gold)
        == _normalize_text(predicted)
    )