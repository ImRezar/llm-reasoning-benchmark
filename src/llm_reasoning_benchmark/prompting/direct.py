"""
Direct Answer prompting.
"""

from __future__ import annotations

from .base import PromptStrategy
from .template_loader import load_template
from ..data.question import Question


class DirectPrompt(PromptStrategy):
    """
    Direct Answer prompting strategy.
    """

    @property
    def name(self) -> str:
        return "direct"

    def build(self, question: Question) -> str:
        template = load_template("direct")
        return template.format(question=question.question)