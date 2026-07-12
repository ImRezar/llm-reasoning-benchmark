from llm_reasoning_benchmark.config import (
    load_experiment_config,
)


def test_load_config():

    config = load_experiment_config(
        "configs/experiment.yaml",
    )

    assert config.dataset == "gsm8k"

    assert config.split == "test"

    assert config.model == "sshleifer/tiny-gpt2"

    assert config.prompting_strategy == "direct"

    assert config.inference_strategy == "single"

    assert config.generation.max_new_tokens == 16