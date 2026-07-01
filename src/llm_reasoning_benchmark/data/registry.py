"""
Dataset registry.

Provides a centralized registry for all benchmark datasets.
"""

from __future__ import annotations

from .base import BaseDataset
from .gsm8k import GSM8KDataset

DATASET_REGISTRY: dict[str, type[BaseDataset]] = {
    "gsm8k": GSM8KDataset,
}