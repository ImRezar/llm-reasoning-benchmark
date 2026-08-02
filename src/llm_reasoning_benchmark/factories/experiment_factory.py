"""
Experiment factory.
"""

from __future__ import annotations

from ..config import ExperimentConfig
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
        config: ExperimentConfig,
    ) -> ExperimentRunner:
        """
        Create an experiment runner for already-selected questions.

        Benchmark construction and dataset selection happen outside the
        factory. The factory is responsible only for creating the model,
        prompting strategy, inference strategy, and experiment runner.
        """

        if not config.questions:
            raise ValueError(
                "ExperimentConfig.questions cannot be empty."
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
            questions=config.questions,
            inference_runner=inference_runner,
        )

        runner.metadata = {
            "temperature": config.generation.temperature,
            "top_p": config.generation.top_p,
            "max_new_tokens": config.generation.max_new_tokens,
            "do_sample": config.generation.do_sample,
            "num_samples": config.generation.num_samples,
            "benchmark_size": len(config.questions),
            "benchmark_dataset": (
                config.questions[0].dataset
            ),
            "benchmark_split": (
                config.questions[0].split
            ),
            "benchmark_question_ids": [
                question.id
                for question in config.questions
            ],
        }

        return runner