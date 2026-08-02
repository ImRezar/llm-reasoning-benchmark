"""Abstract dataset interface."""

from __future__ import annotations
from abc import ABC, abstractmethod
from .question import Question


class BaseDataset(ABC):
    """Abstract base class for all benchmark datasets."""

    @abstractmethod
    def load(self) -> list[Question]:
        """Load the complete dataset
        """
        return NotImplementedError

    @abstractmethod
    def select(
        self,
        question_ids: list[str],
    ):
        """
        Return the selected questions.
        """

    @abstractmethod    
    def sample(
        self,
        n: int,
        seed: int = 42,
    ) -> list [Question]:
        """Return a deterministic sample.
        """
        raise NotImplementedError

    @abstractmethod    
    def validate(self) -> None:
        """Validate dataset integrity.
        """
        raise NotImplementedError