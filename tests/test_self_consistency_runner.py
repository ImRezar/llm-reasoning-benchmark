from llm_reasoning_benchmark.data.question import Question
from llm_reasoning_benchmark.inference import SelfConsistencyRunner
from llm_reasoning_benchmark.models import (
    BaseModel,
    GenerationConfig,
    GenerationResult,
)
from llm_reasoning_benchmark.prompting.cot import ChainOfThoughtPrompt


class DummySCModel(BaseModel):

    @property
    def name(self):
        return "dummy_sc"

    def generate(
        self,
        prompt,
        config,
    ):
        return GenerationResult(
            prompt=prompt,
            response="42",
            parsed_answer="42",
        )

    def generate_many(
        self,
        prompt,
        config,
    ):

        return [
            GenerationResult(
                prompt=prompt,
                response="42",
                parsed_answer="42",
            ),
            GenerationResult(
                prompt=prompt,
                response="41",
                parsed_answer="41",
            ),
            GenerationResult(
                prompt=prompt,
                response="42",
                parsed_answer="42",
            ),
        ]


def test_self_consistency_runner():

    question = Question(
        id="1",
        dataset="gsm8k",
        split="test",
        task="math",
        question="What is 40 + 2?",
        answer="42",
    )

    config = GenerationConfig(
        num_samples=3,
    )

    runner = SelfConsistencyRunner(
        model=DummySCModel(),
        prompt_strategy=ChainOfThoughtPrompt(),
        config=config,
    )

    result = runner.run(question)

    assert result.parsed_answer == "42"