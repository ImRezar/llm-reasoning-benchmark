"""
Tests for the model factory.
"""

from llm_reasoning_benchmark.models import (
    ModelFactory,
)
from llm_reasoning_benchmark.models.backends import (
    TransformersModel,
)


def test_factory_creates_transformers():

    model = ModelFactory.create(
        backend="transformers",
        model_name="sshleifer/tiny-gpt2",
    )

    assert isinstance(
        model,
        TransformersModel,
    )


def test_factory_name():

    model = ModelFactory.create(
        backend="transformers",
        model_name="sshleifer/tiny-gpt2",
    )

    assert model.name == "sshleifer/tiny-gpt2"