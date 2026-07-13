from llm_reasoning_benchmark.data import Question
from llm_reasoning_benchmark.evaluation import (
    accuracy,
    average_latency,
    exact_match,
    num_correct,
    num_incorrect,
)
from llm_reasoning_benchmark.experiments import (
    ExperimentExample,
    ExperimentResult,
)
from llm_reasoning_benchmark.models import (
    GenerationResult,
)


def build_result():

    result = ExperimentResult(
        dataset="gsm8k",
        split="test",
        model="dummy",
        backend="dummy",
        prompting_strategy="direct",
        inference_strategy="single",
    )

    examples = [
        ("2", "2"),
        ("5", "7"),
        ("9", "9"),
    ]

    for index, (gold, pred) in enumerate(examples):

        question = Question(
            id=str(index),
            dataset="gsm8k",
            split="test",
            task="math",
            question="dummy",
            answer=gold,
        )

        generation = GenerationResult(
            prompt="",
            response="",
            parsed_answer=pred,
        )

        result.add(
            ExperimentExample(
                question=question,
                generation=generation,
            )
        )

    result.runtime_seconds = 6.0

    return result


def test_num_correct():

    result = build_result()

    assert num_correct(result) == 2


def test_num_incorrect():

    result = build_result()

    assert num_incorrect(result) == 1


def test_accuracy():

    result = build_result()

    assert accuracy(result) == 2 / 3


def test_exact_match():

    result = build_result()

    assert exact_match(result) == 2 / 3


def test_average_latency():

    result = build_result()

    assert average_latency(result) == 2.0