"""
Pass@k metric.
"""

from __future__ import annotations

from math import comb


def pass_at_k(
    correctness: list[bool],
    k: int,
) -> float:
    """
    Computes pass@k following the Codex paper.

    correctness:
        One boolean per generated sample.

    k:
        Number of samples considered.
    """

    n = len(correctness)

    c = sum(correctness)

    if c == 0:
        return 0.0

    if k >= n:
        return 1.0

    return (
        1.0
        - comb(n - c, k)
        / comb(n, k)
    )