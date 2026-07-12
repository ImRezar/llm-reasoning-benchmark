"""
One evaluated experiment example.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..data import Question
from ..models import GenerationResult


@dataclass(slots=True)
class ExperimentExample:
    """
    Stores one question and its corresponding generation.
    """

    question: Question

    generation: GenerationResult