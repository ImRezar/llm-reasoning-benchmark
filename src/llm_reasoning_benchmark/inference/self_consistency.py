"""
Self-Consistency inference.
"""

from __future__ import annotations

from collections import Counter

from ..models import GenerationResult


class SelfConsistencyAggregator:
    """
    Aggregate multiple generations using majority vote.
    """

    def aggregate(
        self,
        generations: list[GenerationResult],
    ) -> GenerationResult:
        """
        Return the majority-vote prediction.
        """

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