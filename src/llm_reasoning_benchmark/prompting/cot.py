"""
Chain-of-Thought prompting templates
"""

from __future__ import annotations

from .base import PromptStrategy
from ..data.question import Question

class ChainOfThoughtPrompt(PromptStrategy):
    """
    Standard Chain-of-Thought prompting strategy.
    """

    @property
    def name(self,) -> str:
        return "cot"
    
    def build(self, question: Question) -> str:
        return (
            f"{question.question}\n\n"
            "Reason through the problem step by step before giving "
            "your final answer.\n\n"
            "Finish with:\n"
            "Final Answer: <answer>"
        )