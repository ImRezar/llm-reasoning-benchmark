"""
Benchmark split serialization.
"""

from __future__ import annotations

import json
from pathlib import Path

from .split import BenchmarkSplit


class BenchmarkSplitIO:

    @staticmethod
    def save(
        split: BenchmarkSplit,
        path: Path,
    ) -> None:

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                {
                    "dataset": split.dataset,
                    "seed": split.seed,
                    "question_ids": split.question_ids,
                },
                file,
                indent=2,
                ensure_ascii=False,
            )

    @staticmethod
    def load(
        path: Path,
    ) -> BenchmarkSplit:

        with path.open(
            encoding="utf-8",
        ) as file:

            data = json.load(file)

        return BenchmarkSplit(
            dataset=data["dataset"],
            seed=data["seed"],
            question_ids=data["question_ids"],
        )