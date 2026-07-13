"""
Experiment evaluator.
"""

from __future__ import annotations

from .evaluation_result import EvaluationResult
from .metrics import (
    accuracy,
    average_latency,
    exact_match,
    num_correct,
    num_incorrect,
)
from ..experiments import ExperimentResult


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
        )