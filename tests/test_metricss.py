from types import SimpleNamespace

import pytest

from llm_reasoning_benchmark.evaluation.metrics import (
    accuracy,
    exact_match,
    f1_score,
    num_correct,
    num_incorrect,
    average_latency,
    total_input_tokens,
    total_output_tokens,
    mean_output_tokens,
    median_output_tokens,
)


def make_example(
    gold,
    prediction,
    input_tokens=10,
    output_tokens=5,
    latency=1.0,
):
    return SimpleNamespace(
        question=SimpleNamespace(
            answer=gold,
        ),
        generation=SimpleNamespace(
            parsed_answer=prediction,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency=latency,
        ),
    )


def make_experiment(examples, runtime_seconds=4.0):
    return SimpleNamespace(
        examples=examples,
        runtime_seconds=runtime_seconds,
        num_examples=len(examples),
    )


def test_accuracy_and_counts():
    experiment = make_experiment(
        [
            make_example("A", "A"),
            make_example("B", "C"),
            make_example("C", "C"),
            make_example("D", "X"),
        ]
    )

    assert num_correct(experiment) == 2
    assert num_incorrect(experiment) == 2
    assert accuracy(experiment) == 0.5
    assert exact_match(experiment) == 0.5


def test_empty_experiment_metrics():
    experiment = make_experiment([])

    assert accuracy(experiment) == 0.0
    assert exact_match(experiment) == 0.0
    assert num_correct(experiment) == 0
    assert num_incorrect(experiment) == 0
    assert average_latency(experiment) == 0.0
    assert mean_output_tokens(experiment) == 0.0
    assert median_output_tokens(experiment) == 0.0


def test_token_metrics():
    experiment = make_experiment(
        [
            make_example("A", "A", 10, 5),
            make_example("B", "B", 20, 10),
            make_example("C", "X", 30, 15),
        ]
    )

    assert total_input_tokens(experiment) == 60
    assert total_output_tokens(experiment) == 30
    assert mean_output_tokens(experiment) == 10
    assert median_output_tokens(experiment) == 10


def test_average_latency_uses_experiment_runtime():
    experiment = make_experiment(
        [
            make_example("A", "A"),
            make_example("B", "B"),
        ],
        runtime_seconds=6.0,
    )

    assert average_latency(experiment) == 3.0


def test_token_level_f1():
    experiment = make_experiment(
        [
            make_example(
                "the cat sat",
                "the cat sat",
            ),
        ]
    )

    assert f1_score(experiment) == 1.0


def test_token_level_f1_partial_overlap():
    experiment = make_experiment(
        [
            make_example(
                "the cat sat",
                "the cat",
            ),
        ]
    )

    # Precision = 2/2 = 1
    # Recall = 2/3
    # F1 = 2 * 1 * (2/3) / (1 + 2/3)
    assert f1_score(experiment) == pytest.approx(0.8)


def test_token_level_f1_no_overlap():
    experiment = make_experiment(
        [
            make_example(
                "cat",
                "dog",
            ),
        ]
    )

    assert f1_score(experiment) == 0.0