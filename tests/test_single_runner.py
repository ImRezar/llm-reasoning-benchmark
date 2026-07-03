from llm_reasoning_benchmark.data.question import Question
from llm_reasoning_benchmark.inference import SingleInferenceRunner
from llm_reasoning_benchmark.models import (
    BaseModel,
    GenerationConfig,
    GenerationResult,
)
from llm_reasoning_benchmark.prompting.direct import DirectPrompt


class DummyModel(BaseModel):

    @property
    def name(self):
        return "dummy"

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


def test_single_runner():

    question = Question(
        id="1",
        dataset="gsm8k",
        split="test",
        task="math",
        question="What is 40 + 2?",
        answer="42",
    )

    runner = SingleInferenceRunner(
        model=DummyModel(),
        prompt_strategy=DirectPrompt(),
        config=GenerationConfig(),
    )

    result = runner.run(question)

    assert result.response == "42"

    assert result.parsed_answer == "42"

    assert question.question in result.prompt