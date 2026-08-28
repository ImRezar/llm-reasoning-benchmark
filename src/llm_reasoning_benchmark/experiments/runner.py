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

        # ----------------------------------------------------------
        # One-time BoT initialization cost
        # ----------------------------------------------------------
        #
        # These values are deliberately kept separate from the
        # per-example inference cost. The embedding backend and the
        # retriever are initialized once for the experiment, not once
        # for every question.
        #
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

        # ----------------------------------------------------------
        # BoT experiment-level compute statistics
        # ----------------------------------------------------------
        #
        # Each GenerationResult contains accounting for ONE example:
        #
        #   bot_llm_call_count
        #   bot_total_llm_input_tokens
        #   bot_total_llm_output_tokens
        #   bot_total_llm_latency_seconds
        #   bot_retrieval_latency_seconds
        #
        # These values must be summed across ALL examples.
        #
        # The one-time initialization costs above are intentionally
        # excluded from these totals.
        #
        if (
            result.inference_strategy
            == "buffer_of_thought"
        ):

            total_llm_calls = 0
            total_llm_input_tokens = 0
            total_llm_output_tokens = 0
            total_llm_latency = 0.0
            total_retrieval_latency = 0.0
            total_per_example_latency = 0.0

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

                # generation.latency is the complete BoT
                # per-example inference latency:
                #
                #     LLM latency + retrieval latency
                #
                # It excludes the one-time initialization
                # latency captured above.
                total_per_example_latency += float(
                    example.generation.latency
                    or 0.0
                )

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
                "bot_retrieval_latency_seconds"
            ] = total_retrieval_latency

            result.metadata[
                "bot_total_per_example_latency_seconds"
            ] = total_per_example_latency

            result.metadata[
                "bot_inference_latency_seconds"
            ] = total_per_example_latency

        # ----------------------------------------------------------
        # BoT experiment-level retrieval statistics
        # ----------------------------------------------------------

        if (
            result.inference_strategy
            == "buffer_of_thought"
        ):

            fallback_count = 0
            specific_retrieval_count = 0
            no_template_count = 0

            for example in result.examples:

                metadata = (
                    example.generation.metadata
                    or {}
                )

                fallback = metadata.get(
                    "bot_used_general_fallback"
                )

                if fallback is True:
                    fallback_count += 1
                    continue

                if fallback is False:
                    specific_retrieval_count += 1
                    continue

                no_template_count += 1

            total_examples = len(
                result.examples
            )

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

        # Progress describes the complete benchmark. Advance once
        # after each example has been processed, rather than only
        # inside a BoT-specific metadata block.
        progress.advance(
            len(result.examples)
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

        result.metadata["examples"] = (
            progress.total
        )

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