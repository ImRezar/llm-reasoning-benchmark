from llm_reasoning_benchmark.data.gsm8k import GSM8KDataset
from llm_reasoning_benchmark.inference import SingleInferenceRunner
from llm_reasoning_benchmark.models import (
    GenerationConfig,
    TransformersModel,
)
from llm_reasoning_benchmark.prompting.cot import ChainOfThoughtPrompt


def test_end_to_end_pipeline():

    dataset = GSM8KDataset()

    question = dataset.sample(1)[0]

    runner = SingleInferenceRunner(
        model=TransformersModel(
            "sshleifer/tiny-gpt2",
        ),
        prompt_strategy=ChainOfThoughtPrompt(),
        config=GenerationConfig(
            max_new_tokens=20,
        ),
    )

    result = runner.run(question)

    assert isinstance(result.response, str)