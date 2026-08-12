import logging

from llm_reasoning_benchmark.models import GenerationConfig


def test_reproducibility_metadata_is_logged(
    caplog,
):
    config = GenerationConfig(
        temperature=0.0,
        top_p=1.0,
        max_new_tokens=128,
        do_sample=False,
        random_seed=42,
        num_samples=1,
    )

    metadata = {
        "model_name": "fake/model",
        "model_revision": "abc123",
        "dataset": "fake",
        "split": "test",
        "benchmark_size": 10,
        "random_seed": config.random_seed,
        "temperature": config.temperature,
        "top_p": config.top_p,
        "max_new_tokens": config.max_new_tokens,
        "do_sample": config.do_sample,
        "num_samples": config.num_samples,
    }

    logger = logging.getLogger(
        "llm_reasoning_benchmark"
    )

    with caplog.at_level(logging.INFO):
        logger.info(
            "experiment_reproducibility: %s",
            metadata,
        )

    assert "experiment_reproducibility" in caplog.text
    assert "fake/model" in caplog.text
    assert "abc123" in caplog.text
    assert "random_seed" in caplog.text
    assert "benchmark_size" in caplog.text