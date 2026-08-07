"""
Base answer parser.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class AnswerParser(ABC):
    """
    Abstract interface for answer extraction.
    """

    @abstractmethod
    def parse(
        self,
        response: str,
    ) -> str | None:
        """
        Extract the final answer from a model response.
        """
        raise NotImplementedError
