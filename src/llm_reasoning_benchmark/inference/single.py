"""
Single inference execution.
"""

from __future__ import annotations

from ..data.question import Question
from ..models import (
    BaseModel,
    GenerationConfig,
    GenerationResult,
)
from ..prompting.base import PromptStrategy


class SingleInferenceRunner:
    """
    Executes one inference using one prompt strategy.
    """

    def __init__(
        self,
        model: BaseModel,
        prompt_strategy: PromptStrategy,
        config: GenerationConfig,
    ) -> None:

        self.model = model
        self.prompt_strategy = prompt_strategy
        self.config = config

    def run(
        self,
        question: Question,
    ) -> GenerationResult:
        """
        Execute one complete inference.
        """

        prompt = self.prompt_strategy.build(question)

        result = self.model.generate(
            prompt,
            self.config,
        )

        result.prompt = prompt

        return result