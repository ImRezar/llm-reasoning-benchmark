"""
Controlled depth-versus-breadth ablation.

Depth:
    one CoT trajectory with the complete allocated output budget.

Breadth:
    K independent CoT trajectories, each receiving budget/K output
    tokens, followed by self-consistency aggregation.

The two conditions therefore receive the same total allocated
output-token budget.
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import uuid

import torch

from ..config import ExperimentConfig
from ..data.question import Question
from ..models import GenerationConfig

from .experiment_result import (
    ExperimentResult,
)


@dataclass(
    frozen=True,
    slots=True,
)
class DepthBreadthAblationConfig:

    model: str
    questions: list[Question]

    total_output_token_budget: int
    breadth_k: int

    temperature: float = 0.7
    top_p: float = 1.0

    random_seed: int = 42
    deterministic: bool = False

    prompting_strategy: str = "cot"

    def __post_init__(self) -> None:

        if (
            self.total_output_token_budget
            <= 0
        ):

            raise ValueError(
                "total_output_token_budget "
                "must be positive."
            )

        if self.breadth_k < 2:
            raise ValueError(
                "breadth_k must be at least 2."
            )

        if (
            self.total_output_token_budget
            % self.breadth_k
            != 0
        ):

            raise ValueError(
                "total_output_token_budget must be "
                "exactly divisible by breadth_k."
            )

        if not self.questions:
            raise ValueError(
                "DepthBreadthAblationConfig requires "
                "at least one question."
            )

        if self.temperature <= 0.0:
            raise ValueError(
                "Depth-versus-breadth uses stochastic "
                "sampling, so temperature must be > 0."
            )


class DepthBreadthAblationRunner:
    """
    Execute paired depth and breadth conditions.
    """

    def __init__(
        self,
        config: DepthBreadthAblationConfig,
    ) -> None:

        self.config = config

        self.ablation_id = str(
            uuid.uuid4()
        )

    def _validate_questions(
        self,
    ) -> None:

        ids = [
            question.id
            for question
            in self.config.questions
        ]

        if len(ids) != len(set(ids)):
            raise ValueError(
                "Ablation benchmark contains "
                "duplicate question IDs."
            )

        datasets = {
            question.dataset
            for question
            in self.config.questions
        }

        if len(datasets) != 1:
            raise ValueError(
                "Depth-versus-breadth must be run "
                "on one dataset at a time."
            )

    def _build_configs(
        self,
    ) -> tuple[
        ExperimentConfig,
        ExperimentConfig,
    ]:

        total_budget = (
            self.config
            .total_output_token_budget
        )

        per_sample_budget = (
            total_budget
            // self.config.breadth_k
        )

        common = {
            "temperature": (
                self.config.temperature
            ),
            "top_p": self.config.top_p,
            "do_sample": True,
            "random_seed": (
                self.config.random_seed
            ),
            "deterministic": (
                self.config.deterministic
            ),
        }

        depth_config = ExperimentConfig(
            questions=self.config.questions,
            model=self.config.model,
            prompting_strategy=(
                self.config.prompting_strategy
            ),
            inference_strategy="single",
            generation=GenerationConfig(
                **common,
                max_new_tokens=total_budget,
                num_samples=1,
            ),
        )

        breadth_config = ExperimentConfig(
            questions=self.config.questions,
            model=self.config.model,
            prompting_strategy=(
                self.config.prompting_strategy
            ),
            inference_strategy="self_consistency",
            generation=GenerationConfig(
                **common,
                max_new_tokens=per_sample_budget,
                num_samples=self.config.breadth_k,
            ),
        )

        return (
            depth_config,
            breadth_config,
        )

    def _annotate(
        self,
        runner,
        *,
        condition: str,
        per_sample_budget: int,
    ) -> None:

        runner.metadata.update(
            {
                "ablation_family": (
                    "depth_vs_breadth"
                ),
                "ablation_id": (
                    self.ablation_id
                ),
                "ablation_condition": (
                    condition
                ),
                "ablation_budget_unit": (
                    "allocated_output_tokens"
                ),
                "ablation_total_output_token_budget": (
                    self.config
                    .total_output_token_budget
                ),
                "ablation_breadth_k": (
                    self.config.breadth_k
                ),
                "ablation_per_sample_output_token_budget": (
                    per_sample_budget
                ),
                "ablation_budget_allocation_is_matched": (
                    True
                ),
            }
        )

    @staticmethod
    def _release_runner(
        runner,
    ) -> None:

        del runner
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def run(
        self,
    ) -> tuple[
        ExperimentResult,
        ExperimentResult,
    ]:

        self._validate_questions()

        (
            depth_config,
            breadth_config,
        ) = self._build_configs()

        # Import lazily so loading this utility does not create a
        # model before the ablation is actually executed.
        from ..factories.experiment_factory import (
            ExperimentFactory,
        )

        # Run depth first.
        depth_runner = (
            ExperimentFactory.create(
                depth_config
            )
        )

        self._annotate(
            depth_runner,
            condition="depth",
            per_sample_budget=(
                self.config
                .total_output_token_budget
            ),
        )

        depth_result = (
            depth_runner.run()
        )

        self._release_runner(
            depth_runner
        )

        # Run breadth second.
        #
        # The model is deliberately reloaded rather than kept in memory
        # alongside the depth runner. This avoids doubling GPU memory.
        breadth_runner = (
            ExperimentFactory.create(
                breadth_config
            )
        )

        self._annotate(
            breadth_runner,
            condition="breadth",
            per_sample_budget=(
                self.config
                .total_output_token_budget
                // self.config.breadth_k
            ),
        )

        breadth_result = (
            breadth_runner.run()
        )

        self._release_runner(
            breadth_runner
        )

        self._validate_results(
            depth_result,
            breadth_result,
        )

        return (
            depth_result,
            breadth_result,
        )

    def _validate_results(
        self,
        depth: ExperimentResult,
        breadth: ExperimentResult,
    ) -> None:

        depth_ids = [
            example.question.id
            for example
            in depth.examples
        ]

        breadth_ids = [
            example.question.id
            for example
            in breadth.examples
        ]

        if depth_ids != breadth_ids:
            raise ValueError(
                "Depth and breadth conditions did not "
                "evaluate the exact same questions "
                "in the same order."
            )

        if depth.dataset != breadth.dataset:
            raise ValueError(
                "Depth and breadth conditions use "
                "different datasets."
            )

        if depth.model != breadth.model:
            raise ValueError(
                "Depth and breadth conditions use "
                "different models."
            )

        if (
            depth.prompting_strategy
            != breadth.prompting_strategy
        ):

            raise ValueError(
                "Depth and breadth conditions use "
                "different prompting strategies."
            )

        if (
            depth.metadata.get(
                "ablation_id"
            )
            !=
            breadth.metadata.get(
                "ablation_id"
            )
        ):

            raise ValueError(
                "Depth and breadth results do not "
                "belong to the same ablation."
            )

        depth_budget = (
            depth.metadata.get(
                "ablation_total_output_token_budget"
            )
        )

        breadth_budget = (
            breadth.metadata.get(
                "ablation_total_output_token_budget"
            )
        )

        if depth_budget != breadth_budget:
            raise ValueError(
                "Depth and breadth do not share "
                "the same allocated output-token budget."
            )

        if not depth.metadata.get(
            "ablation_budget_allocation_is_matched"
        ):

            raise ValueError(
                "Depth condition is not marked as "
                "budget matched."
            )

        if not breadth.metadata.get(
            "ablation_budget_allocation_is_matched"
        ):

            raise ValueError(
                "Breadth condition is not marked as "
                "budget matched."
            )


__all__ = [
    "DepthBreadthAblationConfig",
    "DepthBreadthAblationRunner",
]