"""
Experiment configuration.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..data.question import Question
from ..models import GenerationConfig

@dataclass(slots=True)
class ExperimentConfig:
    """
    Configuration for one experiment.


    The questions are selected before the experiment configuration is
    created. This keeps benchmark construction separate from experiment
    execution and guarantees that every model and method can receive
    the exact same fixed benchmark examples.
    """

    questions: list[Question]

    model: str

    prompting_strategy: str

    inference_strategy: str

    generation: GenerationConfig
    
    dataset: type | str | None = None

    config_file: str | None = None

    prompt_version: str | None = None
