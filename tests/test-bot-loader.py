from pathlib import Path

from llm_reasoning_benchmark.prompting.buffer_of_thought import (
    BufferLoader,
)


def test_empty_buffer_loads():

    loader = BufferLoader(
        Path("resources/bot/Buffer.json")
    )

    templates = loader.load()

    assert templates == []