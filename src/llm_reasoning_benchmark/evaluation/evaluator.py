"""
Experiment evaluator.
"""

from __future__ import annotations

from ..experiments import ExperimentResult

from .evaluation_result import EvaluationResult
from .metrics import (
    accuracy,
    average_latency,
    exact_match,
    f1_score,
    mean_output_tokens,
    median_output_tokens,
    num_correct,
    num_incorrect,
    total_input_tokens,
    total_output_tokens,
)
from .pass_at_k import (
    mean_pass_at_k,
)
from .token_metrics import (
    accuracy_per_second,
    output_tokens_per_correct_answer,
)


class Evaluator:
    """
    Compute evaluation metrics for an experiment.
    """

    def evaluate(
        self,
        experiment: ExperimentResult,
        k: int = 1,
    ) -> EvaluationResult:
        """
        k is only used for experiments that actually have multiple
        samples per question (currently self-consistency); it's
        ignored otherwise. Defaults to 1 (single-sample expected
        accuracy). Pass a different k explicitly to compute pass@k
        for k > 1, up to GenerationConfig.num_samples.
        """

        result = EvaluationResult(
            accuracy=accuracy(
                experiment
            ),
            exact_match=exact_match(
                experiment
            ),
            num_examples=(
                experiment.num_examples
            ),
            num_correct=num_correct(
                experiment
            ),
            num_incorrect=num_incorrect(
                experiment
            ),
            runtime_seconds=(
                experiment.runtime_seconds
            ),
            average_latency=average_latency(
                experiment
            ),
            total_input_tokens=(
                total_input_tokens(
                    experiment
                )
            ),
            total_output_tokens=(
                total_output_tokens(
                    experiment
                )
            ),
            mean_output_tokens=(
                mean_output_tokens(
                    experiment
                )
            ),
            median_output_tokens=(
                median_output_tokens(
                    experiment
                )
            ),
            f1=f1_score(
                experiment
            ),
            accuracy_per_second=0.0,
            output_tokens_per_correct_answer=None,
            pass_at_k=None,
        )

        result.accuracy_per_second = (
            accuracy_per_second(
                result
            )
        )

        result.output_tokens_per_correct_answer = (
            output_tokens_per_correct_answer(
                experiment
            )
        )

        result.pass_at_k = (
            mean_pass_at_k(
                experiment,
                k=k,
            )
        )

        return result