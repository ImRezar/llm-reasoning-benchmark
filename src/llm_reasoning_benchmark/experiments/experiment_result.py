"""
Experiment result container.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..models import GenerationResult


@dataclass(slots=True)
class ExperimentResult:
    """
    Stores the complete output of a benchmark experiment.
    """

    dataset: str
    split: str

    model: str
    backend: str

    prompting_strategy: str
    inference_strategy: str

    generations: list[GenerationResult] = field(
        default_factory=list,
    )

    runtime_seconds: float = 0.0

    metadata: dict[str, object] = field(
        default_factory=dict,
    )

    @property
    def num_examples(self) -> int:
        """
        Number of processed examples.
        """

        return len(self.generations)

    def add(
        self,
        generation: GenerationResult,
    ) -> None:
        """
        Add one generation result.
        """

        self.generations.append(
            generation,
        )