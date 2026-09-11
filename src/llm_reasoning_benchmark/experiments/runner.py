"""
Experiment runner.
"""

from __future__ import annotations

import time
from datetime import (
    datetime,
    timezone,
)

from .experiment_example import ExperimentExample
from ..data.question import Question
from ..experiments.experiment_result import ExperimentResult
from ..experiments.progress import Progress
from ..inference.single import SingleInferenceRunner
from ..logging import ReproducibilityLogger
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

    @staticmethod
    def _aggregate_bot_stage_costs(
        examples: list[ExperimentExample],
    ) -> dict[str, dict[str, float]]:
        """
        Aggregate numeric stage-cost fields across all evaluated
        examples.

        Expected per-example structure:

            {
                "distillation": {
                    "input_tokens": ...,
                    "output_tokens": ...,
                    "latency_seconds": ...,
                    ...
                },
                "retrieval": {...},
                "instantiation": {...},
                "final_reasoning": {...},
            }

        Only numeric scalar fields are aggregated. Boolean and
        non-numeric descriptive fields are intentionally excluded from
        experiment-level arithmetic.
        """

        totals: dict[str, dict[str, float]] = {}

        for example in examples:

            metadata = (
                example.generation.metadata
                or {}
            )

            stage_costs = metadata.get(
                "bot_stage_costs"
            )

            if not isinstance(
                stage_costs,
                dict,
            ):
                continue

            for stage_name, stage_values in (
                stage_costs.items()
            ):

                if not isinstance(
                    stage_values,
                    dict,
                ):
                    continue

                stage_totals = totals.setdefault(
                    str(stage_name),
                    {},
                )

                for field_name, value in (
                    stage_values.items()
                ):

                    if isinstance(
                        value,
                        bool,
                    ):
                        continue

                    if isinstance(
                        value,
                        (int, float),
                    ):
                        stage_totals[
                            str(field_name)
                        ] = (
                            stage_totals.get(
                                str(field_name),
                                0.0,
                            )
                            + float(value)
                        )

        return totals

    @staticmethod
    def _average_bot_stage_costs(
        stage_totals: dict[str, dict[str, float]],
        num_examples: int,
    ) -> dict[str, dict[str, float]]:
        """
        Compute experiment-level per-example averages for numeric
        stage-cost fields.
        """

        if num_examples <= 0:
            return {}

        return {
            stage_name: {
                field_name: value / num_examples
                for field_name, value in stage_values.items()
            }
            for stage_name, stage_values in stage_totals.items()
        }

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

        runner_metadata = getattr(
            self,
            "metadata",
            {},
        )

        seed = runner_metadata.get(
            "random_seed",
            42,
        )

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

        if hasattr(
            self,
            "metadata",
        ):
            result.metadata.update(
                self.metadata
            )

        # ----------------------------------------------------------
        # One-time BoT initialization cost
        # ----------------------------------------------------------

        if (
            result.inference_strategy
            == "buffer_of_thought"
        ):

            bot_runner = (
                self.inference_runner
            )

            result.metadata[
                "bot_one_time_initialization_latency_seconds"
            ] = getattr(
                bot_runner,
                "bot_one_time_initialization_latency_seconds",
                None,
            )

            result.metadata[
                "embedding_initialization_latency_seconds"
            ] = getattr(
                bot_runner,
                "embedding_initialization_latency_seconds",
                None,
            )

            result.metadata[
                "retriever_initialization_latency_seconds"
            ] = getattr(
                bot_runner,
                "retriever_initialization_latency_seconds",
                None,
            )

            embedding_init = (
                result.metadata.get(
                    "embedding_initialization_latency_seconds"
                )
            )

            retriever_init = (
                result.metadata.get(
                    "retriever_initialization_latency_seconds"
                )
            )

            if (
                isinstance(
                    embedding_init,
                    (int, float),
                )
                and isinstance(
                    retriever_init,
                    (int, float),
                )
            ):
                # Canonical one-time initialization cost is the total
                # initialization overhead, not merely retriever setup.
                result.metadata[
                    "bot_one_time_initialization_latency_seconds"
                ] = (
                    float(embedding_init)
                    + float(retriever_init)
                )

        execution_started_at = (
            datetime.now(
                timezone.utc
            ).isoformat()
        )

        start = time.perf_counter()

        # ----------------------------------------------------------
        # Main experiment loop
        # ----------------------------------------------------------

        for question in questions:

            generation = (
                self.inference_runner.run(
                    question,
                )
            )

            result.add(
                ExperimentExample(
                    question=question,
                    generation=generation,
                )
            )

            # Advance exactly once per evaluated example.
            progress.advance()

        # ----------------------------------------------------------
        # BoT experiment-level statistics
        # ----------------------------------------------------------

        if (
            result.inference_strategy
            == "buffer_of_thought"
        ):

            total_llm_calls = 0
            total_llm_input_tokens = 0
            total_llm_output_tokens = 0
            total_llm_latency = 0.0
            total_retrieval_latency = 0.0
            total_inference_latency = 0.0

            fallback_count = 0
            specific_retrieval_count = 0
            no_template_count = 0

            for example in result.examples:

                metadata = (
                    example.generation.metadata
                    or {}
                )

                total_llm_calls += int(
                    metadata.get(
                        "bot_llm_call_count",
                        0,
                    )
                    or 0
                )

                total_llm_input_tokens += int(
                    metadata.get(
                        "bot_total_llm_input_tokens",
                        0,
                    )
                    or 0
                )

                total_llm_output_tokens += int(
                    metadata.get(
                        "bot_total_llm_output_tokens",
                        0,
                    )
                    or 0
                )

                total_llm_latency += float(
                    metadata.get(
                        "bot_total_llm_latency_seconds",
                        0.0,
                    )
                    or 0.0
                )

                total_retrieval_latency += float(
                    metadata.get(
                        "bot_retrieval_latency_seconds",
                        0.0,
                    )
                    or 0.0
                )

                total_inference_latency += float(
                    example.generation.latency
                    or 0.0
                )

                fallback = metadata.get(
                    "bot_used_general_fallback"
                )

                if fallback is True:
                    fallback_count += 1

                elif fallback is False:
                    specific_retrieval_count += 1

                else:
                    no_template_count += 1

            total_examples = len(
                result.examples
            )

            average_inference_latency = (
                total_inference_latency
                / total_examples
                if total_examples
                else None
            )

            # ------------------------------------------------------
            # Canonical experiment-level BoT statistics
            # ------------------------------------------------------

            result.metadata[
                "bot_llm_call_count"
            ] = total_llm_calls

            result.metadata[
                "bot_total_llm_input_tokens"
            ] = total_llm_input_tokens

            result.metadata[
                "bot_total_llm_output_tokens"
            ] = total_llm_output_tokens

            result.metadata[
                "bot_total_llm_latency_seconds"
            ] = total_llm_latency

            result.metadata[
                "bot_total_retrieval_latency_seconds"
            ] = total_retrieval_latency

            result.metadata[
                "bot_total_inference_latency_seconds"
            ] = total_inference_latency

            result.metadata[
                "bot_average_inference_latency_seconds"
            ] = average_inference_latency

            # ------------------------------------------------------
            # Backward-compatible aliases
            # ------------------------------------------------------

            result.metadata[
                "bot_total_per_example_latency_seconds"
            ] = total_inference_latency

            result.metadata[
                "bot_inference_latency_seconds"
            ] = total_inference_latency

            result.metadata[
                "bot_retrieval_latency_seconds"
            ] = total_retrieval_latency

            # ------------------------------------------------------
            # Retrieval/fallback statistics
            # ------------------------------------------------------

            result.metadata[
                "bot_general_fallback_count"
            ] = fallback_count

            result.metadata[
                "bot_specific_retrieval_count"
            ] = specific_retrieval_count

            result.metadata[
                "bot_no_template_count"
            ] = no_template_count

            result.metadata[
                "bot_general_fallback_rate"
            ] = (
                fallback_count / total_examples
                if total_examples
                else None
            )

            result.metadata[
                "bot_specific_retrieval_rate"
            ] = (
                specific_retrieval_count
                / total_examples
                if total_examples
                else None
            )

            # ------------------------------------------------------
            # Stage-level BoT accounting
            # ------------------------------------------------------

            stage_totals = (
                self._aggregate_bot_stage_costs(
                    result.examples
                )
            )

            result.metadata[
                "bot_stage_costs"
            ] = stage_totals

            result.metadata[
                "bot_average_stage_costs"
            ] = (
                self._average_bot_stage_costs(
                    stage_totals,
                    total_examples,
                )
            )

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

        result.metadata[
            "examples"
        ] = progress.total

        progress.close()

        log_path = (
            ReproducibilityLogger().log(
                result
            )
        )

        result.metadata[
            "reproducibility_log"
        ] = str(
            log_path
        )

        return result