"""
Experiment serialization.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

from ..evaluation import EvaluationResult
from ..experiments import ExperimentResult
from .paths import ensure_directory


class ResultSerializer:
    """
    Save experiment outputs to disk.
    """

    def save(
        self,
        experiment: ExperimentResult,
        evaluation: EvaluationResult,
        output_directory: Path | str,
    ) -> None:

        output_directory = ensure_directory(
            Path(output_directory)
        )

        self._save_experiment(
            experiment,
            output_directory / "experiment.json",
        )

        self._save_evaluation(
            evaluation,
            output_directory / "evaluation.json",
        )

        self._save_predictions(
            experiment,
            output_directory / "predictions.csv",
        )

    def _save_experiment(
        self,
        experiment: ExperimentResult,
        path: Path,
    ) -> None:

        data = {
            "dataset": experiment.dataset,
            "split": experiment.split,
            "model": experiment.model,
            "backend": experiment.backend,
            "prompting_strategy": experiment.prompting_strategy,
            "inference_strategy": experiment.inference_strategy,
            "runtime_seconds": experiment.runtime_seconds,
            "num_examples": experiment.num_examples,
            "metadata": experiment.metadata,
        }

        with path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                data,
                file,
                indent=4,
            )

    def _save_evaluation(
        self,
        evaluation: EvaluationResult,
        path: Path,
    ) -> None:

        with path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                asdict(evaluation),
                file,
                indent=4,
            )

    def _save_predictions(
        self,
        experiment: ExperimentResult,
        path: Path,
    ) -> None:

        with path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.writer(file)

            writer.writerow(
                [
                    "id",
                    "dataset",
                    "split",
                    "question",
                    "gold_answer",
                    "prediction",
                ]
            )

            for example in experiment.examples:

                writer.writerow(
                    [
                        example.question.id,
                        example.question.dataset,
                        example.question.split,
                        example.question.question,
                        example.question.answer,
                        example.generation.parsed_answer,
                    ]
                )