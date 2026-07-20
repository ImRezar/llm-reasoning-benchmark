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
        total_input_tokens=0,
        total_output_tokens=0,
        mean_output_tokens=0.0,
        median_output_tokens=0.0,
        f1=0.5,
        accuracy_per_second=0.025,
        output_tokens_per_correct_answer=0.0,
        pass_at_k=1.0,
    )

    assert result.num_examples == 10

    assert result.num_correct == 5

    assert result.num_incorrect == 5

    assert result.f1 == 0.5

    assert result.accuracy_per_second == 0.025

    assert result.output_tokens_per_correct_answer == 0.0

    assert result.pass_at_k == 1.0