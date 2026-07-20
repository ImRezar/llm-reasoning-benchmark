"""
Experiment runner.
"""

from __future__ import annotations

import time

from .experiment_example import ExperimentExample
from ..data.base import BaseDataset
from ..experiments.experiment_result import ExperimentResult
from ..experiments.progress import Progress
from ..inference.single import SingleInferenceRunner


class ExperimentRunner:
    """
    Execute an experiment over an entire dataset.
    """

    def __init__(
        self,
        dataset: BaseDataset,
        inference_runner: SingleInferenceRunner,
    ) -> None:

        self.dataset = dataset
        self.inference_runner = inference_runner

    def run(
        self,
        questions: list | None = None,
    ) -> ExperimentResult:
        
        if questions is None:
            questions = self.dataset.load()

        progress = Progress(
            total=len(questions),
        )

        result = ExperimentResult(
            dataset=self.dataset.DATASET_NAME,
            split=self.dataset.split,
            model=self.inference_runner.model.name,
            backend="transformers",
            prompting_strategy= self.inference_runner.prompting_strategy_name,
            inference_strategy=self.inference_runner.inference_strategy_name,
        )
        if hasattr(self, "metadata"):
            result.metadata.update(self.metadata)

        start = time.perf_counter()

        for question in questions:

            generation = self.inference_runner.run(
                question,
            )

            result.add(
                ExperimentExample(
                    question=question,
                     generation=generation
                )
            )   

            progress.advance()

        end = time.perf_counter()

        result.runtime_seconds = end - start

        result.metadata["examples"] = progress.total

        return result