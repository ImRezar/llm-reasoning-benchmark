"""
Evaluation framework.
"""

from .evaluation_result import (
    EvaluationResult,
)
from .evaluator import (
    Evaluator,
)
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
    pass_at_k,
)
from .rroc import (
    RROCResult,
    compute_rroc,
)
from .token_metrics import (
    accuracy_per_second,
    output_tokens_per_correct_answer,
)

__all__ = [
    "EvaluationResult",
    "Evaluator",
    "accuracy",
    "exact_match",
    "f1_score",
    "num_correct",
    "num_incorrect",
    "average_latency",
    "total_input_tokens",
    "total_output_tokens",
    "mean_output_tokens",
    "median_output_tokens",
    "accuracy_per_second",
    "output_tokens_per_correct_answer",
    "pass_at_k",
    "RROCResult",
    "compute_rroc",
]