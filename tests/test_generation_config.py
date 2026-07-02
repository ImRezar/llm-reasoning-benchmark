from llm_reasoning_benchmark.models import GenerationConfig


def test_default_generation_config():
    cfg = GenerationConfig()

    assert cfg.temperature == 0.0
    assert cfg.num_samples == 1