"""
Experiment evaluator.
"""

from __future__ import annotations

from ..experiments import ExperimentResult

from .evaluation_result import EvaluationResult
from .metrics import (
    accuracy,
    exact_match,
    f1_score,
    num_correct,
    num_incorrect,
    average_latency,
    total_input_tokens,
    total_output_tokens,
    mean_output_tokens,
    median_output_tokens,
)

from .token_metrics import (
    accuracy_per_second,
    output_tokens_per_correct_answer,
)

class Evaluator:
    """
    Computes evaluation metrics for an experiment.
    """

    def evaluate(
        self,
        experiment: ExperimentResult,
    ) -> EvaluationResult:

        result = EvaluationResult(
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
            f1=f1_score(experiment),
            accuracy_per_second=0.0,
            output_tokens_per_correct_answer=0.0,
            pass_at_k=1.0,
        )

        result.accuracy_per_second = (
            accuracy_per_second(result)
        )

        result.output_tokens_per_correct_answer = (
            output_tokens_per_correct_answer(experiment)
        )

        return result