"""
Abstract interface for prompting strategies.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from ..data.question import Question

class PromptStrategy(ABC):
    """
    Base class for prompting strategies.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """ Unique prompting strategy name. """
    
    @abstractmethod
    def build(self, question:Question) -> str:
        """
        Construct the prompt presented to the model.
        """
    