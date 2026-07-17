from llm_reasoning_benchmark.prompting.buffer_of_thought.similarity import (
    cosine_similarity,
)


def test_identical_vectors():

    score = cosine_similarity(
        [1, 0],
        [1, 0],
    )

    assert score == 1.0