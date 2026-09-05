"""
Chain-of-Thought prompting templates
"""

from __future__ import annotations

from .base import PromptStrategy


class ChainOfThoughtPrompt(PromptStrategy):
    """
    Standard Chain-of-Thought prompting strategy.
    """

    @property
    def name(self) -> str:
        return "chain_of_thought"