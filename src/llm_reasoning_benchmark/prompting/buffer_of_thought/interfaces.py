"""
Interfaces used by Buffer-of-Thought.
"""

from __future__ import annotations

from abc import ABC
from abc import abstractmethod


class EmbeddingBackend(ABC):
    """
    Abstract embedding backend.
    """

    @abstractmethod
    def encode(
        self,
        texts: list[str],
    ) -> list:
        """
        Encode texts into embedding vectors.
        """
        raise NotImplementedError