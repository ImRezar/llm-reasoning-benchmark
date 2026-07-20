from llm_reasoning_benchmark.models import (
    TransformersModel,
    GenerationConfig,
)


def test_token_accounting():

    model = TransformersModel(
        "sshleifer/tiny-gpt2"
    )

    result = model.generate(
        "What is 2 + 2?",
        GenerationConfig(
            max_new_tokens=8,
            do_sample=False,
        ),
    )

    assert result.input_tokens > 0

    assert result.output_tokens >= 0