"""
Progress tracking utilities.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from tqdm.auto import tqdm


@dataclass(slots=True)
class Progress:
    """
    Tracks experiment progress with a lightweight question-level
    progress bar.

    The progress bar advances exactly once per completed benchmark
    question. It performs no GPU/CPU/RAM monitoring and does not
    introduce background workers or additional inference work.
    """

    total: int

    current: int = 0

    _bar: tqdm = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._bar = tqdm(
            total=self.total,
            desc="Inference",
            unit="question",
            ncols=110,
            dynamic_ncols=False,
            leave=True,
            bar_format=(
                "{desc}: "
                "{percentage:3.0f}%|{bar:40}| "
                "{n_fmt}/{total_fmt} "
                "[{elapsed}<{remaining}, "
                "{rate_inv_fmt}, "
                "{postfix}]"
            ),
        )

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

    @property
    def remaining(self) -> int:
        return max(
            self.total - self.current,
            0,
        )

    def advance(self) -> None:
        if self.finished:
            return

        self.current += 1

        # Update the postfix before the redraw so the displayed
        # remaining count corresponds to the displayed question count.
        self._bar.set_postfix(
            remaining=self.remaining,
            refresh=False,
        )
        self._bar.update(1)

    def close(self) -> None:
        self._bar.close()
