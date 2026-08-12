import pytest

from llm_reasoning_benchmark.evaluation.pass_at_k import pass_at_k


def test_pass_at_k_no_correct_samples():
    assert pass_at_k(
        [False, False, False],
        2,
    ) == 0.0


def test_pass_at_k_all_correct():
    assert pass_at_k(
        [True, True, True],
        2,
    ) == 1.0


def test_pass_at_k_when_k_equals_n():
    assert pass_at_k(
        [True, False, False],
        3,
    ) == 1.0


def test_pass_at_k_known_case():
    result = pass_at_k(
        [True, False, False, False],
        2,
    )

    assert result == pytest.approx(
        1 - (3 / 4) * (2 / 3)
    )