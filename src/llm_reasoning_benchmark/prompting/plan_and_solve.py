"""
Plan-and-Solve prompting.
"""

from __future__ import annotations

from .base import PromptStrategy
from .template_loader import load_template
from ..data.question import Question


class PlanAndSolvePrompt(PromptStrategy):
    """
    Plan-and-Solve prompting strategy.
    """

    @property
    def name(self) -> str:
        return "plan_and_solve"

    def build(self, question: Question) -> str:
        template = load_template("plan_and_solve")
        return template.format(
            question=question.question,
        )