from llm_reasoning_benchmark.evaluation import (
    EvaluationResult,
)


def test_evaluation_result():

    result = EvaluationResult(
        accuracy=0.5,
        exact_match=0.5,
        num_examples=10,
        num_correct=5,
        num_incorrect=5,
        runtime_seconds=20.0,
        average_latency=2.0,
    )

    assert result.num_examples == 10

    assert result.num_correct == 5

    assert result.num_incorrect == 5