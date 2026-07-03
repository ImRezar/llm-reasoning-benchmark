from llm_reasoning_benchmark.inference import (
    SelfConsistencyAggregator,
)
from llm_reasoning_benchmark.models import (
    GenerationResult,
)


def test_majority_vote():

    generations = [

        GenerationResult(
            prompt="",
            response="",
            parsed_answer="17",
        ),

        GenerationResult(
            prompt="",
            response="",
            parsed_answer="18",
        ),

        GenerationResult(
            prompt="",
            response="",
            parsed_answer="17",
        ),

    ]

    result = SelfConsistencyAggregator().aggregate(
        generations
    )

    assert result.parsed_answer == "17"

    