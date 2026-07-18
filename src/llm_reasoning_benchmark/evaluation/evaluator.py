"""
Experiment evaluator.
"""

from __future__ import annotations

from ..experiments import ExperimentResult

from .evaluation_result import EvaluationResult
from .metrics import (
    accuracy,
    exact_match,
    num_correct,
    num_incorrect,
    average_latency,
    total_input_tokens,
    total_output_tokens,
    mean_output_tokens,
    median_output_tokens,
)


class Evaluator:
    """
    Computes evaluation metrics for an experiment.
    """

    def evaluate(
        self,
        experiment: ExperimentResult,
    ) -> EvaluationResult:

        return EvaluationResult(
            accuracy=accuracy(experiment),
            exact_match=exact_match(experiment),
            num_examples=experiment.num_examples,
            num_correct=num_correct(experiment),
            num_incorrect=num_incorrect(experiment),
            runtime_seconds=experiment.runtime_seconds,
            average_latency=average_latency(experiment),
            total_input_tokens=total_input_tokens(experiment),
            total_output_tokens=total_output_tokens(experiment),
            mean_output_tokens=mean_output_tokens(experiment),
            median_output_tokens=median_output_tokens(experiment),
        )