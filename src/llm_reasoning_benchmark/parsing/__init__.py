"""
Answer parsing.
"""

from __future__ import annotations

from .base import AnswerParser
from .default import (
    DefaultAnswerParser,
    MULTIPLE_CHOICE_DATASETS,
    MULTIPLE_CHOICE_LETTERS,
    NUMERIC_DATASETS,
    TRUE_FALSE_UNKNOWN_DATASETS,
    YES_NO_DATASETS,
)

__all__ = [
    "AnswerParser",
    "DefaultAnswerParser",
    "NUMERIC_DATASETS",
    "MULTIPLE_CHOICE_DATASETS",
    "MULTIPLE_CHOICE_LETTERS",
    "YES_NO_DATASETS",
    "TRUE_FALSE_UNKNOWN_DATASETS",
]
