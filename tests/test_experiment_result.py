from llm_reasoning_benchmark.experiments import (
    ExperimentResult,
)
from llm_reasoning_benchmark.models import (
    GenerationResult,
)


def test_add_generation():

    result = ExperimentResult(
        dataset="gsm8k",
        split="test",
        model="dummy",
        backend="dummy",
        prompting_strategy="cot",
        inference_strategy="single",
    )

    generation = GenerationResult(
        prompt="p",
        response="r",
        parsed_answer="42",
    )

    result.add(generation)

    assert result.num_examples == 1