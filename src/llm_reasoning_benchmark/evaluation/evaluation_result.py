"""
Evaluation result.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class EvaluationResult:
    """
    Stores the metrics computed for an experiment.
    """

    accuracy: float

    exact_match: float

    num_examples: int

    num_correct: int

    num_incorrect: int

    runtime_seconds: float

    average_latency: float

    metadata: dict[str, object] = field(
        default_factory=dict,
    )