"""
Evaluation result container.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class EvaluationResult:
    """
    Aggregated evaluation metrics for one experiment.
    """

    accuracy: float
    exact_match: float

    num_examples: int
    num_correct: int
    num_incorrect: int

    runtime_seconds: float
    average_latency: float

    total_input_tokens: int | None
    total_output_tokens: int | None

    mean_output_tokens: float | None
    median_output_tokens: float | None

    f1: float

    accuracy_per_second: float
    output_tokens_per_correct_answer: float | None

    pass_at_k: float | None