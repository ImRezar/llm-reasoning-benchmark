"""
Configuration loader.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from ..models import GenerationConfig

from .experiment_config import ExperimentConfig

def load_experiment_config(
        path : str | Path,
) -> ExperimentConfig:
    """
    Load and experiment configuration from YAML
    """
    path = Path(path)

    with path.open(
        "r",
        encoding = "utf-8",
    ) as file:
        
        data = yaml.safe_load(file)

    generation = GenerationConfig(
        **data["generation"],
    )

    return ExperimentConfig(
        dataset=data["dataset"],
        split=data["split"],
        model=data["model"],
        prompting_strategy=data["prompting_strategy"],
        inference_strategy=data["inference_strategy"],
        generation=generation,
    )