from llm_reasoning_benchmark.evaluation import (
    EvaluationResult,
)

from llm_reasoning_benchmark.evaluation.token_metrics import (
    accuracy_per_second,
)


def build_result():

    return EvaluationResult(
        accuracy=0.8,
        exact_match=0.8,
        num_examples=10,
        num_correct=8,
        num_incorrect=2,
        runtime_seconds=4.0,
        average_latency=0.4,
        total_input_tokens=500,
        total_output_tokens=800,
        mean_output_tokens=80,
        median_output_tokens=75,
        f1=1.0,
        accuracy_per_second=1.0 / 1.5,
        output_tokens_per_correct_answer=0.0,
        pass_at_k=1.0,
    )


def test_total_tokens():

    result = build_result()

    assert result.total_output_tokens == 800


def test_mean_tokens():

    result = build_result()

    assert result.mean_output_tokens == 80


def test_median_tokens():

    result = build_result()

    assert result.median_output_tokens == 75


def test_accuracy_per_second():

    result = build_result()

    assert accuracy_per_second(result) == 0.2