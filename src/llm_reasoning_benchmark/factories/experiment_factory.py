"""
Experiment factory.
"""

from __future__ import annotations

from ..config import ExperimentConfig
from ..data.registry import DATASET_REGISTRY
from ..inference.registry import INFERENCE_REGISTRY
from ..models import TransformersModel
from ..prompting.registry import PROMPT_REGISTRY
from ..experiments import ExperimentRunner

class ExperimentFactory:
    """
    Build a complete experiment from a configuration.
    """

    @staticmethod
    def create(
        config : ExperimentConfig,
    ) ->ExperimentRunner:
        dataset = DATASET_REGISTRY[
            config.dataset
        ](
            split = config.split
        )

        model = TransformersModel(
            config.model
        )

        prompt = PROMPT_REGISTRY[
            config.prompting_strategy
        ]()

        inference_runner = INFERENCE_REGISTRY[
            config.inference_strategy
        ](
            model = model,
            prompt_strategy = prompt,
            config = config.generation
        )

        return ExperimentRunner(
            dataset=dataset,
            inference_runner=inference_runner
        )
        
