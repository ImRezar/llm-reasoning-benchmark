"""
Reasoning-budget sensitivity analysis.

This module is an analysis runner, not a seventh primary reasoning
method. It evaluates the same fixed benchmark under several
max_new_tokens budgets while holding the model, prompting strategy,
benchmark, seed policy, and other generation settings constant.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from ..config import ExperimentConfig
from ..data.question import Question
from ..io import ResultSerializer
from ..models import GenerationConfig


@dataclass(frozen=True, slots=True)
class ReasoningBudgetSensitivityConfig:
    """Configuration for a budget-sensitivity sweep."""

    questions: list[Question]
    model: str
    prompting_strategy: str
    inference_strategy: str
    budgets: tuple[int, ...]
    output_root: Path | str
    temperature: float = 0.0
    top_p: float = 1.0
    do_sample: bool = False
    random_seed: int = 42
    deterministic: bool = False
    num_samples: int = 1

    def __post_init__(self) -> None:
        if not self.questions:
            raise ValueError(
                "ReasoningBudgetSensitivityConfig requires at least "
                "one question."
            )

        if not self.budgets:
            raise ValueError(
                "At least one reasoning budget is required."
            )

        if any(budget <= 0 for budget in self.budgets):
            raise ValueError(
                "All reasoning budgets must be positive integers."
            )

        if len(self.budgets) != len(set(self.budgets)):
            raise ValueError(
                "Reasoning budgets must be unique."
            )

        if self.inference_strategy == "self_consistency":
            if self.num_samples <= 1:
                raise ValueError(
                    "Self-consistency budget sweeps require num_samples > 1."
                )
            if not self.do_sample or self.temperature <= 0:
                raise ValueError(
                    "Self-consistency budget sweeps require sampled generation."
                )


class ReasoningBudgetSensitivityRunner:
    """Run one fixed benchmark across a sequence of generation budgets."""

    def __init__(
        self,
        config: ReasoningBudgetSensitivityConfig,
    ) -> None:
        self.config = config

    def _build_experiment_config(
        self,
        budget: int,
    ) -> ExperimentConfig:
        generation = GenerationConfig(
            max_new_tokens=budget,
            temperature=self.config.temperature,
            top_p=self.config.top_p,
            do_sample=self.config.do_sample,
            random_seed=self.config.random_seed,
            deterministic=self.config.deterministic,
            num_samples=self.config.num_samples,
        )

        return ExperimentConfig(
            questions=self.config.questions,
            model=self.config.model,
            prompting_strategy=self.config.prompting_strategy,
            inference_strategy=self.config.inference_strategy,
            generation=generation,
        )

    def run(self) -> dict[int, object]:
        """Execute the full budget sweep and return EvaluationResults by budget."""
        results: dict[int, object] = {}
        output_root = Path(self.config.output_root)
        output_root.mkdir(parents=True, exist_ok=True)

        from ..evaluation import Evaluator
        from ..factories import ExperimentFactory

        evaluator = Evaluator()
        serializer = ResultSerializer()

        for budget in sorted(self.config.budgets):
            experiment_config = self._build_experiment_config(budget)
            runner = ExperimentFactory.create(experiment_config)

            runner.metadata.update(
                {
                    "analysis_family": "reasoning_budget_sensitivity",
                    "budget_sensitivity_budget": budget,
                    "budget_sensitivity_budgets": list(
                        sorted(self.config.budgets)
                    ),
                    "budget_sensitivity_same_questions": True,
                }
            )

            experiment = runner.run()
            evaluation = evaluator.evaluate(experiment)

            result_dir = output_root / f"budget_{budget}"
            serializer.save(
                experiment,
                evaluation,
                result_dir,
            )

            results[budget] = evaluation

        return results


__all__ = [
    "ReasoningBudgetSensitivityConfig",
    "ReasoningBudgetSensitivityRunner",
]
