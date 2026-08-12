from llm_reasoning_benchmark.inference.self_consistency import (
    SelfConsistencyAggregator,
)
from llm_reasoning_benchmark.models import GenerationResult


def make_generation(
    answer,
    input_tokens,
    output_tokens,
    latency,
):
    return GenerationResult(
        prompt="prompt",
        response=f"answer {answer}",
        parsed_answer=answer,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency=latency,
    )


def test_self_consistency_aggregates_costs():
    generations = [
        make_generation("A", 10, 5, 1.0),
        make_generation("B", 10, 8, 1.5),
        make_generation("A", 10, 6, 1.2),
    ]

    result = SelfConsistencyAggregator().aggregate(
        generations,
        gold_answer="A",
    )

    assert result.parsed_answer == "A"

    assert result.input_tokens == 30
    assert result.output_tokens == 19
    assert result.latency == 3.7

    assert result.metadata[
        "self_consistency_num_samples"
    ] == 3

    assert result.metadata[
        "self_consistency_sample_answers"
    ] == ["A", "B", "A"]

    assert result.metadata[
        "self_consistency_sample_correct"
    ] == [True, False, True]