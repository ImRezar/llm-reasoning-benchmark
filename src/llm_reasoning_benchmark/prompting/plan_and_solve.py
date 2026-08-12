"""
Plan-and-Solve prompting.
"""

from __future__ import annotations

from .base import PromptStrategy


class PlanAndSolvePrompt(PromptStrategy):
    """
    Plan-and-Solve prompting strategy.
    """

    @property
    def name(self) -> str:
        return "plan_and_solve"
