"""Experiment configuration."""

from __future__ import annotations

from dataclasses import dataclass

from ..data.question import Question
from ..models import GenerationConfig


@dataclass(slots=True)
class ExperimentConfig:
    """Configuration for one experiment over fixed questions."""

    questions: list[Question]
    model: str
    prompting_strategy: str
    inference_strategy: str
    generation: GenerationConfig

    # Provenance fields. They are optional until the final design-freeze
    # milestone, but can already be recorded by launch scripts.
    config_file: str | None = None
    prompt_version: str | None = None
