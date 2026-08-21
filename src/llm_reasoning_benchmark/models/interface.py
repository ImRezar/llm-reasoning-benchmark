"""
Abstract model interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from .generation_config import GenerationConfig
from .generation_result import GenerationResult

from dataclasses import replace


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
     ### Here is generate_many()
    def generate_many(
        self,
        prompt: str,
        config: GenerationConfig,
    ) -> list[GenerationResult]:
        """
        Default implementation used by Self-Consistency.
        """

        return [
            self.generate(
                prompt,
                replace(config, random_seed=config.random_seed + i),
            )
            for i in range(config.num_samples)
        ]