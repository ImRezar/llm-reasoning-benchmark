"""
Self-Consistency inference.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

from ..data.question import Question
from ..models import (
    BaseModel,
    GenerationConfig,
    GenerationResult,
)
from ..prompting.base import PromptStrategy
from ..evaluation.answer_matching import answers_match

def _sum_or_none(
    values: list[int | float | None],
) -> int | float | None:
    """
    Sum a list of per-sample values, or return None if any value is
    missing -- mirrors metrics.py's convention of returning None
    rather than silently undercounting when accounting is incomplete.
    """

    if any(value is None for value in values):
        return None

    return sum(values)


class SelfConsistencyAggregator:
    """
    Aggregate multiple generations using majority vote.

    Returns the winning-answer generation's text/parsed_answer as
    before, but with its cost fields (input_tokens, output_tokens,
    latency) replaced by the TOTAL across all N samples -- self-
    consistency's real compute cost is paying for every sample, not
    just the one whose answer happened to win the vote. Per-sample
    answers and correctness (when gold_answer is supplied) are stored
    in metadata so pass@k can be computed downstream without needing
    any changes to ExperimentExample/ExperimentResult.
    """

    def aggregate(
        self,
        generations: list[GenerationResult],
        gold_answer: object | None = None,
        dataset: str | None = None,
    ) -> GenerationResult:

        if not generations:
            raise ValueError("No generations provided.")

        answers = [
            g.parsed_answer
            for g in generations
            if g.parsed_answer is not None
        ]

        # ----------------------------------------------------------
        # Handle the case where every generation failed to parse.
        # ----------------------------------------------------------

        no_parsed_answer = not answers

        if no_parsed_answer:
            winner = None
            counts = Counter()

            # Use the first generation as the representative output.
            # Its parsed_answer remains None.
            winning_generation = generations[0]

        else:
            counts = Counter(answers)

            winner = sorted(
                counts.items(),
                key=lambda item: (-item[1], item[0]),
            )[0][0]

            winning_generation = None

            for generation in generations:
                if generation.parsed_answer == winner:
                    winning_generation = generation
                    break

            if winning_generation is None:
                raise RuntimeError(
                    "Majority answer could not be recovered."
                )

        per_sample_answers = [
            g.parsed_answer for g in generations
        ]

        per_sample_correct = (
            [
                answers_match(
                    gold_answer,
                    answer,
                    dataset,
                )
                for answer in per_sample_answers
            ]
            if gold_answer is not None
            else None
        )

        aggregated_metadata = dict(
            winning_generation.metadata or {}
        )

        aggregated_metadata.update(
            {
                "self_consistency_num_samples": len(generations),
                "self_consistency_winning_answer": winner,
                "self_consistency_vote_counts": dict(counts),
                "self_consistency_sample_answers": per_sample_answers,
                "self_consistency_sample_correct": per_sample_correct,
                "self_consistency_no_parsed_answer": no_parsed_answer,
                "self_consistency_per_sample_input_tokens": [
                    g.input_tokens for g in generations
                ],
                "self_consistency_per_sample_output_tokens": [
                    g.output_tokens for g in generations
                ],
                "self_consistency_per_sample_latency": [
                    g.latency for g in generations
                ],
            }
        )

        return replace(
            winning_generation,
            input_tokens=_sum_or_none(
                [g.input_tokens for g in generations]
            ),
            output_tokens=_sum_or_none(
                [g.output_tokens for g in generations]
            ),
            latency=_sum_or_none(
                [g.latency for g in generations]
            ),
            metadata=aggregated_metadata,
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
            generations,
            gold_answer=question.answer,
            dataset=question.dataset,
        )
