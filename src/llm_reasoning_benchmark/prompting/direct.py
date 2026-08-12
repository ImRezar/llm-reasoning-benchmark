"""
Direct Answer prompting.
"""

from __future__ import annotations

from .base import PromptStrategy


class DirectPrompt(PromptStrategy):
    """
    Direct Answer prompting strategy.
    """

    @property
    def name(self) -> str:
        return "direct"
