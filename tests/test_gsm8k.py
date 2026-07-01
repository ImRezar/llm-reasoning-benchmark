from llm_reasoning_benchmark.data.gsm8k import GSM8KDataset


def test_extract_answer():
    loader = GSM8KDataset()

    assert (
        loader._extract_final_answer(
            "Reasoning...\n#### 123"
        )
        == "123"
    )


def test_sampling_is_deterministic():
    loader = GSM8KDataset()
    loader.load()

    sample1 = loader.sample(5, seed=42)
    sample2 = loader.sample(5, seed=42)

    assert sample1 == sample2