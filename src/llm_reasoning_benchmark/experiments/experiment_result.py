"""
Experiment result container.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .experiment_example import ExperimentExample


@dataclass(slots=True)
class ExperimentResult:
    """
    Stores the complete output of an experiment.
    """

    dataset: str
    split: str

    model: str
    backend: str

    prompting_strategy: str
    inference_strategy: str

    examples: list[ExperimentExample] = field(
        default_factory=list,
    )

    runtime_seconds: float = 0.0

    metadata: dict[str, object] = field(
        default_factory=dict,
    )

    @property
    def num_examples(self) -> int:

        return len(self.examples)

    def add(
        self,
        example: ExperimentExample,
    ) -> None:

        self.examples.append(example)