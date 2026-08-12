import pytest
from types import SimpleNamespace

from llm_reasoning_benchmark.evaluation.token_metrics import (
    accuracy_per_second,
    output_tokens_per_correct_answer,
)


def make_experiment(examples, runtime_seconds):
    return SimpleNamespace(
        examples=examples,
        runtime_seconds=runtime_seconds,
        num_examples=len(examples),
    )


def make_example(gold, prediction, output_tokens):
    return SimpleNamespace(
        question=SimpleNamespace(answer=gold),
        generation=SimpleNamespace(
            parsed_answer=prediction,
            output_tokens=output_tokens,
        ),
    )


def test_accuracy_per_second():
    result = SimpleNamespace(
        num_correct=5,
        accuracy=0.5,
        runtime_seconds=10.0,
    )

    assert accuracy_per_second(result) == pytest.approx(0.5)


def test_accuracy_per_second_zero_runtime():
    result = SimpleNamespace(
        num_correct=5,
        accuracy=0.5,
        runtime_seconds=0.0,
    )

    assert accuracy_per_second(result) == pytest.approx(0.5)


def test_output_tokens_per_correct_answer():
    experiment = make_experiment(
        [
            make_example("A", "A", 10),
            make_example("B", "X", 100),
            make_example("C", "C", 20),
        ],
        runtime_seconds=10,
    )

    assert (
        output_tokens_per_correct_answer(experiment)
        == 65.0
    )


def test_output_tokens_per_correct_answer_no_correct_answers():
    experiment = make_experiment(
        [
            make_example("A", "X", 10),
            make_example("B", "Y", 20),
        ],
        runtime_seconds=10,
    )

    assert (
        output_tokens_per_correct_answer(experiment)
        is None
    )