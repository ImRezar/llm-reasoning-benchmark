"""
Chain-of-Draft prompting.
"""

from __future__ import annotations
from tempfile import template

from .base import PromptStrategy
from ..data.question import Question
from .template_loader import load_template


class ChainOfDraftPrompt(PromptStrategy):
    """
    Chain-of-Draft prompting.
    """

    @property
    def name(self) -> str:
        return "cod"
    
    def build(self, question: Question) -> str:
        template = load_template("cod")
        return template.format(question=question.question)