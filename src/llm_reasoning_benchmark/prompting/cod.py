"""
Chain-of-Draft prompting.
"""

from __future__ import annotations

from .base import PromptStrategy


class ChainOfDraftPrompt(PromptStrategy):
    """
    Chain-of-Draft prompting.
    """

    @property
    def name(self) -> str:
        return "chain_of_draft"
