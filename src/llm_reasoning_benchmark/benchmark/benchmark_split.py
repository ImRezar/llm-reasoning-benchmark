"""
Benchmark split representation.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class BenchmarkSplit:
    """
    Represents one fixed benchmark split.
    """

    dataset: str

    split: str

    version: int

    ids: list[str]

    metadata: dict | None = None

    @property
    def size(self) -> int:

        return len(self.ids)