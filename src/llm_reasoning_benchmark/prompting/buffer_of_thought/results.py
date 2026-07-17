"""
Intermediate BoT pipeline results.
"""

from __future__ import annotations

from dataclasses import dataclass

from .thought_template import ThoughtTemplate


@dataclass(slots=True)
class DistillationResult:
    """
    Output of the problem distillation stage.
    """

    text: str


@dataclass(slots=True)
class RetrievalResult:
    """
    Output of semantic retrieval.
    """

    template: ThoughtTemplate | None
    similarity: float | None


@dataclass(slots=True)
class InstantiationResult:
    """
    Output of template instantiation.
    """

    text: str