"""
Self-Consistency inference.
"""

from __future__ import annotations

from collections import Counter

from ..data.question import Question
from ..models import (
    BaseModel,
    GenerationConfig,
    GenerationResult,
)
from ..prompting.base import PromptStrategy


class SelfConsistencyAggregator:
    """
    Aggregate multiple generations using majority vote.
    """

    def aggregate(
        self,
        generations: list[GenerationResult],
    ) -> GenerationResult:

        if not generations:
            raise ValueError("No generations provided.")

        answers = [
            g.parsed_answer
            for g in generations
            if g.parsed_answer is not None
        ]

        if not answers:
            raise ValueError(
                "None of the generations contain a parsed answer."
            )

        counts = Counter(answers)

        winner = sorted(
            counts.items(),
            key=lambda item: (-item[1], item[0]),
        )[0][0]

        for generation in generations:
            if generation.parsed_answer == winner:
                return generation

        raise RuntimeError(
            "Majority answer could not be recovered."
        )


class SelfConsistencyRunner:
    """
    Execute Self-Consistency inference.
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
        self.aggregator = SelfConsistencyAggregator()

    @property
    def prompting_strategy_name(self) -> str:
        return self.prompt_strategy.name


    @property
    def inference_strategy_name(self) -> str:
        return "self_consistency"

    def run(
        self,
        question: Question,
    ) -> GenerationResult:

        prompt = self.prompt_strategy.build(question)

        generations = self.model.generate_many(
            prompt,
            self.config,
        )

        for generation in generations:
            generation.prompt = prompt

        return self.aggregator.aggregate(
            generations
        )