from llm_reasoning_benchmark.evaluation import pass_at_k


def test_pass_at_k_no_correct():

    assert pass_at_k(
        [False, False, False],
        1,
    ) == 0.0


def test_pass_at_k_all_correct():

    assert pass_at_k(
        [True, True, True],
        1,
    ) == 1.0


def test_pass_at_k_single():

    assert pass_at_k(
        [True],
        1,
    ) == 1.0


def test_pass_at_k_partial():

    value = pass_at_k(
        [True, False, False],
        2,
    )

    assert 0.0 < value < 1.0