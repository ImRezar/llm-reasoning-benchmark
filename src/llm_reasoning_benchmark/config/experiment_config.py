"""
Experiment configuration.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..models import GenerationConfig


@dataclass(slots=True)
class ExperimentConfig:
    """
    Configuration for one experiment.
    """

    dataset: str

    split: str

    model: str

    prompting_strategy: str

    inference_strategy: str

    generation: GenerationConfig