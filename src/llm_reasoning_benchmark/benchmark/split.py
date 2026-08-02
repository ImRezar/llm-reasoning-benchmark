"""
Benchmark split.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class BenchmarkSplit:
    """
    Fixed benchmark split.
    """

    dataset: str

    seed: int

    question_ids: list[str]