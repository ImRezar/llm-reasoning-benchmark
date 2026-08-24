"""
Experiment factory.
"""

from __future__ import annotations
import uuid

from ..config import ExperimentConfig
from ..inference.registry import INFERENCE_REGISTRY
from ..models import TransformersModel
from ..prompting.registry import PROMPT_REGISTRY
from ..experiments import ExperimentRunner

from transformers import set_seed

from ..answer_types import (
    answer_type_for_dataset,
)
from ..prompting.provenance import (
    template_provenance,
)

# Registry key(s) whose inference strategy relies on voting across
# multiple sampled generations. If GenerationConfig.num_samples isn't
# actually > 1 for one of these, the strategy would silently run as a
# single generation while still being labeled/reported as
# self-consistency. VERIFY this matches whatever key(s) are actually
# registered in INFERENCE_REGISTRY for self-consistency in your project
# -- adjust if it differs from "self_consistency".
SELF_CONSISTENCY_STRATEGIES = {"self_consistency"}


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
        
        experiment_id = str(
            uuid.uuid4()
        )

        if (
            config.inference_strategy in SELF_CONSISTENCY_STRATEGIES
            and config.generation.num_samples <= 1
        ):
            raise ValueError(
                f"inference_strategy={config.inference_strategy!r} "
                "requires GenerationConfig.num_samples > 1 to vote "
                "across multiple generations; got "
                f"num_samples={config.generation.num_samples}."
            )

        set_seed(
            config.generation.random_seed,
            deterministic=config.generation.deterministic,
        )

        model = TransformersModel(
            config.model,
            dataset=config.questions[0].dataset,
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

        model_metadata = model.metadata

        answer_types = sorted(
            {
                answer_type_for_dataset(
                    question.dataset
                )
                for question in config.questions
            }
        )

        prompt_provenance = (
            template_provenance(
                config.prompting_strategy,
                answer_types,
            )
        )

        content_sha256 = (
            prompt_provenance[
                "content_sha256"
            ]
        )

        prompt_version = (
            f"sha256:{content_sha256[:16]}"
        )

        prompt_provenance[
            "prompt_version"
        ] = prompt_version

        runner = ExperimentRunner(
            questions=config.questions,
            inference_runner=inference_runner,
        )

        # Some datasets (ReClor, LogiQA2) select questions from
        # multiple source splits combined -- recording only
        # config.questions[0].split would misrepresent what was
        # actually evaluated. Record every distinct split present.
        unique_splits = sorted(
            {
                question.split
                for question in config.questions
                if question.split is not None
            }
        )
        benchmark_split = (
            "+".join(unique_splits)
            if unique_splits
            else config.questions[0].split
        )

        runner.metadata = {
            "experiment_id": experiment_id,

            "temperature": config.generation.temperature,
            "top_p": config.generation.top_p,
            "max_new_tokens": config.generation.max_new_tokens,
            "do_sample": config.generation.do_sample,
            "num_samples": config.generation.num_samples,

            "random_seed": config.generation.random_seed,
            "deterministic": config.generation.deterministic,

            "model_metadata": model_metadata,

            "benchmark_size": len(config.questions),
            "benchmark_dataset": (
                config.questions[0].dataset
            ),
            "benchmark_split": benchmark_split,
            "benchmark_question_ids": [
                question.id
                for question in config.questions
            ],
            
            #"model_metadata": model.metadata,

            "prompt_provenance": prompt_provenance,
            "prompt_version": prompt_version,

            "config_file": config.config_file,
        }

        return runner
