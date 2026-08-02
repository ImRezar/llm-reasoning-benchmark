"""
Dataset registry.

Provides a centralized registry for all benchmark datasets.
"""

from __future__ import annotations

from .base import BaseDataset
from .gsm8k import GSM8KDataset
from .gsm_plus import GSMPlusDataset
from .math import MathDataset
from .commonsenseqa import CommonsenseQADataset
from .strategyqa import StrategyQADataset
from .csqa2 import CSQA2Dataset
from .reclor import ReClorDataset
from .logicqa2 import LogicQA2Dataset
from .proofwriter import ProofWriterDataset

DATASET_REGISTRY: dict[str, type[BaseDataset]] = {
    "gsm8k": GSM8KDataset,
    "gsm_plus": GSMPlusDataset,
    "math": MathDataset,

    "commonsenseqa": CommonsenseQADataset,
    "strategyqa": StrategyQADataset,
    "csqa2": CSQA2Dataset,

    "reclor": ReClorDataset,
    "logicqa2": LogicQA2Dataset,
    "proofwriter": ProofWriterDataset,
}