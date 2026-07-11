"""
End-to-end test using the model factory.
"""

from llm_reasoning_benchmark.models import (
    GenerationConfig,
    ModelFactory,
)


def test_factory_generation():

    model = ModelFactory.create(
        backend="transformers",
        model_name="sshleifer/tiny-gpt2",
    )

    config = GenerationConfig(
        max_new_tokens=10,
    )

    result = model.generate(
        "Final Answer:",
        config,
    )

    assert isinstance(
        result.response,
        str,
    )

    assert len(
        result.response,
    ) > 0