"""
Progress tracking utilities.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class Progress:
    """
    Tracks experiment progress.
    """

    total: int

    current: int = 0

    @property
    def finished(self) -> bool:
        return self.current >= self.total

    @property
    def fraction(self) -> float:

        if self.total == 0:
            return 0.0

        return self.current / self.total

    @property
    def percentage(self) -> float:

        return self.fraction * 100.0

    def advance(self) -> None:

        if not self.finished:
            self.current += 1