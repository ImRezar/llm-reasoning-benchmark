import pytest

from llm_reasoning_benchmark.models import GenerationConfig


def test_default_generation_config_is_valid():
    config = GenerationConfig()

    assert config.temperature == 0.0
    assert config.top_p == 1.0
    assert config.max_new_tokens == 512
    assert config.do_sample is False
    assert config.random_seed == 42
    assert config.num_samples == 1


def test_self_consistency_requires_sampling():
    with pytest.raises(ValueError, match="do_sample=True"):
        GenerationConfig(
            num_samples=5,
            do_sample=False,
            temperature=0.7,
        )


def test_self_consistency_requires_positive_temperature():
    with pytest.raises(ValueError, match="temperature > 0"):
        GenerationConfig(
            num_samples=5,
            do_sample=True,
            temperature=0.0,
        )


def test_valid_self_consistency_configuration():
    config = GenerationConfig(
        num_samples=5,
        do_sample=True,
        temperature=0.7,
    )

    assert config.num_samples == 5
    assert config.do_sample is True
    assert config.temperature == 0.7