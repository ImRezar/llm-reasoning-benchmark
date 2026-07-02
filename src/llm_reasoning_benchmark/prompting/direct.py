"""
    Direct Answer prompting strategy.
"""

from __future__ import annotations

from .base import PromptStrategy
from ..data.question import Question

class DirectPrompt(PromptStrategy):

    @property
    def name(self) -> str:
        return "direct"

    def build(self, question: Question) -> str:
        return (
            f"{question.question}\n\n"
            "Provide only the final answer."
        )