from llm_reasoning_benchmark.data import Question
from llm_reasoning_benchmark.experiments import (
    ExperimentExample,
    ExperimentResult,
)
from llm_reasoning_benchmark.models import GenerationResult


def test_add_example():

    result = ExperimentResult(
        dataset="gsm8k",
        split="test",
        model="dummy",
        backend="dummy",
        prompting_strategy="cot",
        inference_strategy="single",
    )

    question = Question(
        id="1",
        dataset="gsm8k",
        split="test",
        task="math",
        question="1+1",
        answer="2",
    )

    generation = GenerationResult(
        prompt="",
        response="",
        parsed_answer="2",
    )

    result.add(
        ExperimentExample(
            question=question,
            generation=generation,
        )
    )

    assert result.num_examples == 1