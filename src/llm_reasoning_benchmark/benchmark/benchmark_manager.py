"""
Benchmark split manager.
"""

from __future__ import annotations

import json
from pathlib import Path

from .benchmark_split import BenchmarkSplit


class BenchmarkManager:
    """
    Load and save benchmark splits.
    """

    DEFAULT_DIRECTORY = Path("benchmark_splits")

    @staticmethod
    def _filename_for(dataset: str) -> str:
        """
        Convert a dataset name into a safe filename.
        """
        return dataset.replace("/", "__").replace(" ", "_")

    @classmethod
    def save(
        cls,
        split: BenchmarkSplit,
        directory: Path | str | None = None,
    ) -> None:

        if directory is None:
            directory = cls.DEFAULT_DIRECTORY

        directory = Path(directory)
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        path = directory / f"{cls._filename_for(split.dataset)}.json"

        with path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                {
                    "dataset": split.dataset,
                    "split": split.split,
                    "version": split.version,
                    "ids": split.ids,
                    "metadata": split.metadata,
                },
                file,
                indent=2,
                ensure_ascii=False,
            )

    @classmethod
    def load(
        cls,
        dataset: str,
        directory: Path | str | None = None,
    ) -> BenchmarkSplit:

        if directory is None:
            directory = cls.DEFAULT_DIRECTORY

        directory = Path(directory)
        path = directory / f"{cls._filename_for(dataset)}.json"

        with path.open(
            encoding="utf-8",
        ) as file:

            data = json.load(file)

        return BenchmarkSplit(
            dataset=data["dataset"],
            split=data["split"],
            version=data["version"],
            ids=data["ids"],
            metadata=data.get("metadata"),
        )