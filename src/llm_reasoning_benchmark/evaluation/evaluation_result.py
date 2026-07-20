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

    total_input_tokens: int
    total_output_tokens: int

    mean_output_tokens: float
    median_output_tokens: float

    f1: float
    
    accuracy_per_second: float
    output_tokens_per_correct_answer: float

    pass_at_k: float

    metadata: dict[str, object] = field(
        default_factory=dict,
    )