"""
Chain-of-Draft prompting.
"""

from __future__ import annotations

from .base import PromptStrategy
from ..data.question import Question


class ChainOfDraftPrompt(PromptStrategy):
    """
    Chain-of-Draft prompting.
    """

    @property
    def name(self) -> str:
        return "cod"

    def build(self, question: Question) -> str:
        return (
            f"{question.question}\n\n"
            "Think using a short draft consisting of only the essential "
            "reasoning steps. Avoid unnecessary explanation.\n\n"
            "Finish with:\n"
            "Final Answer: <answer>"
        )