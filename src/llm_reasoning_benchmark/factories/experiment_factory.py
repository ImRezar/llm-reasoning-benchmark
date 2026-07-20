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

        if config.inference_strategy == "buffer_of_thought":

            inference_runner = INFERENCE_REGISTRY[
                "buffer_of_thought"
            ](
                model=model,
                config=config.generation,
            )

        else:

            prompt = PROMPT_REGISTRY[
                config.prompting_strategy
            ]

            inference_runner = INFERENCE_REGISTRY[
                config.inference_strategy
            ](
                model=model,
                prompt_strategy=prompt,
                config=config.generation,
            )
        runner = ExperimentRunner(
            dataset=dataset,
            inference_runner=inference_runner,
        )
        runner.metadata = {
            "temperature": config.generation.temperature,
            "top_p": config.generation.top_p,
            "max_new_tokens": config.generation.max_new_tokens,
            "do_sample": config.generation.do_sample,
            "num_samples": config.generation.num_samples,
        }
        return runner
        return ExperimentRunner(
            dataset=dataset,
            inference_runner=inference_runner
        )
        
