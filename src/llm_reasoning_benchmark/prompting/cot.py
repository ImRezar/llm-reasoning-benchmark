"""
Chain-of-Thought prompting templates
"""

from __future__ import annotations

from regex import template

from .base import PromptStrategy
from ..data.question import Question
from .template_loader import load_template

class ChainOfThoughtPrompt(PromptStrategy):
    """
    Standard Chain-of-Thought prompting strategy.
    """

    @property
    def name(self,) -> str:
        return "cot"
    
    
    def build(self, question: Question) -> str:
        template = load_template("cot")
        return template.format(question=question.question)