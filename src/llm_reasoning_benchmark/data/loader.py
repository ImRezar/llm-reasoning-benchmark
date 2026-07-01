#"Public entry point for dataset loading."
"""
Unified dataset loader.
"""

from __future__ import annotations

from .base import BaseDataset
from .registry import DATASET_REGISTRY


def load_dataset(
    name: str,
    split: str = "test",
) -> BaseDataset:
    """
    Construct a dataset loader by name.
    """

    name = name.lower()

    if name not in DATASET_REGISTRY:
        available = ", ".join(sorted(DATASET_REGISTRY))

        raise ValueError(
            f"Unknown dataset '{name}'. "
            f"Available datasets: {available}"
        )

    dataset_class = DATASET_REGISTRY[name]

    return dataset_class(split=split)