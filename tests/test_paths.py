from pathlib import Path

from llm_reasoning_benchmark.io import (
    ensure_directory,
)


def test_ensure_directory(tmp_path):

    directory = tmp_path / "results"

    returned = ensure_directory(
        directory,
    )

    assert directory.exists()

    assert directory.is_dir()

    assert returned == directory