"""
Benchmark split builder.
"""

from __future__ import annotations

from pathlib import Path

from ..data.base import BaseDataset

from .benchmark_manager import BenchmarkManager
from .benchmark_split import BenchmarkSplit
from .difficulty import (
    analyse_questions,
    canonical_dataset_name,
    select_records,
)


class BenchmarkBuilder:
    """
    Build deterministic benchmark splits and difficulty summaries.
    """

    def __init__(
        self,
        dataset: BaseDataset,
        seed: int = 42,
    ) -> None:

        self.dataset = dataset
        self.seed = seed

    @property
    def canonical_name(self) -> str:
        """
        The stable, short dataset key ("math", "gsm_plus", "csqa2",
        "reclor", ...) used consistently for difficulty analysis AND
        for naming saved benchmark-split files.

        Using self.dataset.DATASET_NAME directly here was the bug:
        it varies wildly by class -- "ReClor", "jeggers/competition_math",
        "qintongli/GSM-Plus" -- so BenchmarkManager.save() and a caller's
        later BenchmarkManager.load("math") could silently point at two
        different files (or an old stale one) with no error, since
        _filename_for() does no canonicalization on its own. Routing
        everything through canonical_dataset_name() guarantees the
        saved filename always matches the short name used everywhere
        else in the system (Question.dataset, difficulty.py's alias
        table), regardless of what each dataset class calls itself.
        """
        return canonical_dataset_name(self.dataset.DATASET_NAME)

    def summarize(self):
        """
        Summarize the dataset difficulty characteristics.
        """

        questions = self.dataset.load()
        summary, _ = analyse_questions(
            self.canonical_name,
            questions,
        )
        return summary

    def build(
        self,
        size: int = 80,
        version: int = 1,
        output_directory: Path | str | None = None,
    ) -> BenchmarkSplit:
        """
        Build and persist a deterministic benchmark split.
        """

        questions = self.dataset.load()

        summary, records = analyse_questions(
            self.canonical_name,
            questions,
        )

        selected_records = select_records(
            self.canonical_name,
            records,
            size=size,
            seed=self.seed,
        )

        split = BenchmarkSplit(
            dataset=self.canonical_name,
            split=self.dataset.split,
            version=version,
            ids=[
                record.question.id
                for record in selected_records
            ],
            metadata={
                "builder": "BenchmarkBuilder",
                "seed": self.seed,
                "requested_size": size,
                "selected_size": len(selected_records),
                "difficulty_summary": summary.to_dict(),
                "selected_observations": [
                    record.to_dict()
                    for record in selected_records
                ],
            },
        )

        BenchmarkManager.save(
            split,
            output_directory,
        )

        return split
