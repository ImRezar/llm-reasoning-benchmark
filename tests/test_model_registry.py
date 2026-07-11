"""
Tests for the model registry.
"""

import pytest

from llm_reasoning_benchmark.models import (
    BaseModel,
    ModelRegistry,
)


class DummyBackend(BaseModel):
    """
    Dummy backend used only for testing.
    """

    @property
    def name(self) -> str:
        return "dummy"

    def generate(self, prompt, config):
        raise NotImplementedError

    def generate_many(self, prompt, config):
        raise NotImplementedError


def test_register_backend():

    ModelRegistry.register(
        "dummy_backend",
        DummyBackend,
    )

    backend = ModelRegistry.get(
        "dummy_backend",
    )

    assert backend is DummyBackend


def test_duplicate_registration():

    with pytest.raises(ValueError):

        ModelRegistry.register(
            "dummy_backend",
            DummyBackend,
        )


def test_unknown_backend():

    with pytest.raises(ValueError):

        ModelRegistry.get(
            "does_not_exist",
        )