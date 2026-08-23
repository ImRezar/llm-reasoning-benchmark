"""
Legacy configuration loader.

Deprecated: official experiments use a frozen benchmark manifest plus
ExperimentConfig(questions=...). This module remains temporarily for
backward compatibility with old development notebooks.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import yaml

from ..models import GenerationConfig
from .experiment_config import ExperimentConfig


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    """Load the legacy YAML configuration for backward compatibility."""
    warnings.warn(
        "load_experiment_config() is deprecated. Official experiments "
        "must load a fixed BenchmarkSplit, select its question IDs, and "
        "construct ExperimentConfig(questions=...).",
        DeprecationWarning,
        stacklevel=2,
    )

    path = Path(path)
    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    raise RuntimeError(
        "The legacy YAML experiment schema is no longer an official "
        "execution path. Use scripts/run_experiment.py instead."
    )
