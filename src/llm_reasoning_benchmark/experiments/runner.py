"""
Experiment runner.
"""

from __future__ import annotations

import time
from unittest import result

from .experiment_example import ExperimentExample
from ..data.question import Question
from ..experiments.experiment_result import ExperimentResult
from ..experiments.progress import Progress
from ..inference.single import SingleInferenceRunner
from datetime import datetime, timezone
from ..logging import (
    ReproducibilityLogger,
)

from ..utils.reproducibility import set_global_seed

class ExperimentRunner:
    """
    Execute an experiment over a fixed set of selected questions.
    """

    def __init__(
        self,
        questions: list[Question],
        inference_runner: SingleInferenceRunner,
    ) -> None:

        if not questions:
            raise ValueError(
                "ExperimentRunner requires at least one question."
            )

        self.questions = questions
        self.inference_runner = inference_runner

    def run(
        self,
        questions: list[Question] | None = None,
    ) -> ExperimentResult:
        """
        Run the experiment.

        If questions are supplied explicitly, they override the
        questions stored in the runner. Normally, callers should use
        runner.run() because the fixed benchmark questions are already
        stored in the runner.
        """

        runner_metadata = getattr(self, "metadata", {})

        seed = runner_metadata.get("random_seed", 42)

        set_global_seed(
            int(seed)
        )

        if questions is None:
            questions = self.questions

        if not questions:
            raise ValueError(
                "No questions were provided for the experiment."
            )

        progress = Progress(
            total=len(questions),
        )

        first_question = questions[0]

        # Some datasets (ReClor, LogiQA2) select questions from
        # multiple source splits combined -- recording only
        # first_question.split would misrepresent what was actually
        # evaluated in the saved experiment/evaluation output. Record
        # every distinct split present instead.
        unique_splits = sorted(
            {
                question.split
                for question in questions
                if question.split is not None
            }
        )
        combined_split = (
            "+".join(unique_splits)
            if unique_splits
            else first_question.split
        )

        result = ExperimentResult(
            dataset=first_question.dataset,
            split=combined_split,
            model=self.inference_runner.model.name,
            backend="transformers",
            prompting_strategy=(
                self.inference_runner
                .prompting_strategy_name
            ),
            inference_strategy=(
                self.inference_runner
                .inference_strategy_name
            ),
        )

        if hasattr(self, "metadata"):
            result.metadata.update(
                self.metadata
            )

        execution_started_at = (
            datetime.now(
                timezone.utc
            ).isoformat()
        )

        start = time.perf_counter()

        for question in questions:

            generation = self.inference_runner.run(
                question,
            )

            result.add(
                ExperimentExample(
                    question=question,
                    generation=generation,
                )
            )

            progress.advance()

        end = time.perf_counter()

        result.runtime_seconds = (
            end - start
        )

        execution_finished_at = (
            datetime.now(
                timezone.utc
            ).isoformat()
        )

        result.metadata[
            "execution_started_at"
        ] = execution_started_at

        result.metadata[
            "execution_finished_at"
        ] = execution_finished_at

        result.metadata[
            "execution_timestamp"
        ] = execution_started_at

        result.metadata["examples"] = (
            progress.total
        )

        log_path = ReproducibilityLogger().log(
            result
        )

        result.metadata[
            "reproducibility_log"
        ] = str(
            log_path
        )

        return result
