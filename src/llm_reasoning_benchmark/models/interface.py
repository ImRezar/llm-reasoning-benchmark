"""
Abstract model interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from .generation_config import GenerationConfig
from .generation_result import GenerationResult


class BaseModel(ABC):
    """
    Abstract interface implemented by every language model.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """
        Model name.
        """

    @abstractmethod
    def generate(
        self,
        prompt: str,
        config: GenerationConfig,
    ) -> GenerationResult:
        """
        Generate one response.
        """

    def generate_many(
        self,
        prompt: str,
        config: GenerationConfig,
    ) -> list[GenerationResult]:
        """
        Default implementation used by Self-Consistency.
        """

        return [
            self.generate(prompt, config)
            for _ in range(config.num_samples)
        ]