from llm_reasoning_benchmark.models import (
    GenerationConfig,
    TransformersModel,
)


def test_backend_loads():

    model = TransformersModel(
        "sshleifer/tiny-gpt2",
    )

    config = GenerationConfig(
        max_new_tokens=10,
    )

    result = model.generate(
        "Final Answer:",
        config,
    )

    assert isinstance(result.response, str)
    assert len(result.response) > 0