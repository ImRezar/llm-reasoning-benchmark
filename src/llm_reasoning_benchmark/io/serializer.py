"""
Experiment serialization.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from ..evaluation import EvaluationResult
from ..experiments import ExperimentResult
from .paths import ensure_directory
from ..evaluation.answer_matching import answers_match


class ResultSerializer:
    """
    Save experiment outputs to disk.
    """

    @staticmethod
    def _first_metadata_value(
        metadata: dict[str, object],
        *keys: str,
        default=None,
    ):
        """
        Return the first present, non-None metadata value.

        Canonical BoT metadata uses bot_* names. Older experiment
        outputs may contain unprefixed names, so those remain supported
        as fallbacks for compatibility.
        """

        for key in keys:
            if key in metadata:
                value = metadata[key]

                if value is not None:
                    return value

        return default

    @staticmethod
    def _bot_metadata(
        experiment: ExperimentResult,
    ) -> dict[str, object]:
        """
        Build the serialized experiment-level BoT schema.

        Canonical internal names are bot_*.
        Serialized field names remain compact for compatibility.
        """

        experiment_metadata = (
            experiment.metadata or {}
        )

        generation_metadata: dict[str, object] = {}

        if experiment.examples:
            generation_metadata = (
                experiment.examples[0]
                .generation
                .metadata
                or {}
            )

        enabled = (
            experiment.inference_strategy
            == "buffer_of_thought"
        )

        return {
            # ------------------------------------------------------
            # BoT activation/configuration
            # ------------------------------------------------------

            "enabled": enabled,

            "embedding_backend": (
                ResultSerializer._first_metadata_value(
                    experiment_metadata,
                    "bot_embedding_backend",
                    "embedding_backend",
                    default=(
                        generation_metadata.get(
                            "embedding_backend"
                        )
                    ),
                )
            ),

            "similarity_threshold": (
                ResultSerializer._first_metadata_value(
                    experiment_metadata,
                    "bot_similarity_threshold",
                    "similarity_threshold",
                    default=(
                        generation_metadata.get(
                            "similarity_threshold"
                        )
                    ),
                )
            ),

            "top_k": (
                ResultSerializer._first_metadata_value(
                    experiment_metadata,
                    "bot_top_k",
                    "top_k",
                    default=(
                        generation_metadata.get(
                            "top_k"
                        )
                    ),
                )
            ),

            "buffer_size": (
                ResultSerializer._first_metadata_value(
                    experiment_metadata,
                    "bot_buffer_size",
                    "buffer_size",
                    default=(
                        generation_metadata.get(
                            "buffer_size"
                        )
                    ),
                )
            ),

            "general_template_count": (
                ResultSerializer._first_metadata_value(
                    experiment_metadata,
                    "bot_general_template_count",
                    default=None,
                )
            ),

            # ------------------------------------------------------
            # Retrieval/fallback statistics
            # ------------------------------------------------------

            "general_fallback_count": (
                ResultSerializer._first_metadata_value(
                    experiment_metadata,
                    "bot_general_fallback_count",
                )
            ),

            "specific_retrieval_count": (
                ResultSerializer._first_metadata_value(
                    experiment_metadata,
                    "bot_specific_retrieval_count",
                )
            ),

            "no_template_count": (
                ResultSerializer._first_metadata_value(
                    experiment_metadata,
                    "bot_no_template_count",
                )
            ),

            "general_fallback_rate": (
                ResultSerializer._first_metadata_value(
                    experiment_metadata,
                    "bot_general_fallback_rate",
                )
            ),

            "specific_retrieval_rate": (
                ResultSerializer._first_metadata_value(
                    experiment_metadata,
                    "bot_specific_retrieval_rate",
                )
            ),

            # ------------------------------------------------------
            # One-time initialization cost
            # ------------------------------------------------------

            "one_time_initialization_latency_seconds": (
                ResultSerializer._first_metadata_value(
                    experiment_metadata,
                    "bot_one_time_initialization_latency_seconds",
                )
            ),

            "embedding_initialization_latency_seconds": (
                ResultSerializer._first_metadata_value(
                    experiment_metadata,
                    "embedding_initialization_latency_seconds",
                    "bot_embedding_initialization_latency_seconds",
                )
            ),

            "retriever_initialization_latency_seconds": (
                ResultSerializer._first_metadata_value(
                    experiment_metadata,
                    "retriever_initialization_latency_seconds",
                    "bot_retriever_initialization_latency_seconds",
                )
            ),

            # ------------------------------------------------------
            # Aggregate BoT compute
            # ------------------------------------------------------

            "llm_call_count": (
                ResultSerializer._first_metadata_value(
                    experiment_metadata,
                    "bot_llm_call_count",
                    "llm_call_count",
                    default=(
                        generation_metadata.get(
                            "bot_llm_call_count"
                        )
                    ),
                )
            ),

            "total_llm_input_tokens": (
                ResultSerializer._first_metadata_value(
                    experiment_metadata,
                    "bot_total_llm_input_tokens",
                    "total_llm_input_tokens",
                    default=(
                        generation_metadata.get(
                            "bot_total_llm_input_tokens"
                        )
                    ),
                )
            ),

            "total_llm_output_tokens": (
                ResultSerializer._first_metadata_value(
                    experiment_metadata,
                    "bot_total_llm_output_tokens",
                    "total_llm_output_tokens",
                    default=(
                        generation_metadata.get(
                            "bot_total_llm_output_tokens"
                        )
                    ),
                )
            ),

            "total_llm_latency_seconds": (
                ResultSerializer._first_metadata_value(
                    experiment_metadata,
                    "bot_total_llm_latency_seconds",
                    "total_llm_latency_seconds",
                    default=(
                        generation_metadata.get(
                            "bot_total_llm_latency_seconds"
                        )
                    ),
                )
            ),

            "retrieval_latency_seconds": (
                ResultSerializer._first_metadata_value(
                    experiment_metadata,
                    "bot_total_retrieval_latency_seconds",
                    "bot_retrieval_latency_seconds",
                    "retrieval_latency_seconds",
                    default=(
                        generation_metadata.get(
                            "bot_retrieval_latency_seconds"
                        )
                    ),
                )
            ),

            # Canonical total inference latency.
            "total_inference_latency_seconds": (
                ResultSerializer._first_metadata_value(
                    experiment_metadata,
                    "bot_total_inference_latency_seconds",
                )
            ),

            # Canonical average per-example inference latency.
            "average_inference_latency_seconds": (
                ResultSerializer._first_metadata_value(
                    experiment_metadata,
                    "bot_average_inference_latency_seconds",
                )
            ),

            # Backward-compatible legacy field.
            "total_per_example_latency_seconds": (
                ResultSerializer._first_metadata_value(
                    experiment_metadata,
                    "bot_total_per_example_latency_seconds",
                    "bot_total_inference_latency_seconds",
                )
            ),

            # Backward-compatible legacy field.
            "inference_latency_seconds": (
                ResultSerializer._first_metadata_value(
                    experiment_metadata,
                    "bot_inference_latency_seconds",
                    "bot_total_inference_latency_seconds",
                )
            ),

            # ------------------------------------------------------
            # Stage-level cost accounting
            # ------------------------------------------------------

            "stage_costs": (
                ResultSerializer._first_metadata_value(
                    experiment_metadata,
                    "bot_stage_costs",
                    "stage_costs",
                    default=None,
                )
            ),

            "average_stage_costs": (
                ResultSerializer._first_metadata_value(
                    experiment_metadata,
                    "bot_average_stage_costs",
                    "average_stage_costs",
                    default=None,
                )
            ),
        }

    @staticmethod
    def _is_correct(
        question,
        generation,
    ) -> bool:
        """
        Use exactly the same answer semantics as Evaluator.
        """

        return answers_match(
            question.answer,
            generation.parsed_answer,
            question.dataset,
        )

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
            experiment,
            evaluation,
            output_directory / "evaluation.json",
        )

        self._save_predictions(
            experiment,
            output_directory / "predictions.csv",
        )

        self._save_traces(
            experiment,
            output_directory / "traces.jsonl",
        )

    def _save_experiment(
        self,
        experiment: ExperimentResult,
        path: Path,
    ) -> None:

        data = {
            "experiment_id": (
                experiment.metadata.get(
                    "experiment_id"
                )
            ),
            "dataset": experiment.dataset,
            "split": experiment.split,
            "model": experiment.model,
            "backend": experiment.backend,
            "prompting_strategy": (
                experiment.prompting_strategy
            ),
            "inference_strategy": (
                experiment.inference_strategy
            ),
            "runtime_seconds": (
                experiment.runtime_seconds
            ),
            "num_examples": (
                experiment.num_examples
            ),
            "generation": {
                "temperature": (
                    experiment.metadata.get(
                        "temperature"
                    )
                ),
                "top_p": (
                    experiment.metadata.get(
                        "top_p"
                    )
                ),
                "max_new_tokens": (
                    experiment.metadata.get(
                        "max_new_tokens"
                    )
                ),
                "do_sample": (
                    experiment.metadata.get(
                        "do_sample"
                    )
                ),
                "num_samples": (
                    experiment.metadata.get(
                        "num_samples"
                    )
                ),
            },
            "metadata": (
                experiment.metadata
            ),
            "prompt_version": (
                experiment.metadata.get(
                    "prompt_version"
                )
            ),
            "prompt_provenance": (
                experiment.metadata.get(
                    "prompt_provenance"
                )
            ),
        }

        with path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                data,
                file,
                indent=2,
                ensure_ascii=False,
            )

    def _save_evaluation(
        self,
        experiment: ExperimentResult,
        evaluation: EvaluationResult,
        path: Path,
    ) -> None:

        data = {
            "experiment_id": (
                experiment.metadata.get(
                    "experiment_id"
                )
            ),
            "dataset": experiment.dataset,
            "split": experiment.split,
            "model": experiment.model,
            "backend": experiment.backend,
            "prompting_strategy": (
                experiment.prompting_strategy
            ),
            "inference_strategy": (
                experiment.inference_strategy
            ),
            "runtime_seconds": (
                experiment.runtime_seconds
            ),
            "num_examples": (
                experiment.num_examples
            ),
            "generation": {
                "temperature": (
                    experiment.metadata.get(
                        "temperature"
                    )
                ),
                "top_p": (
                    experiment.metadata.get(
                        "top_p"
                    )
                ),
                "max_new_tokens": (
                    experiment.metadata.get(
                        "max_new_tokens"
                    )
                ),
                "do_sample": (
                    experiment.metadata.get(
                        "do_sample"
                    )
                ),
                "num_samples": (
                    experiment.metadata.get(
                        "num_samples"
                    )
                ),
            },
            "bot": self._bot_metadata(
                experiment
            ),
            "metrics": {
                "accuracy": (
                    evaluation.accuracy
                ),
                "exact_match": (
                    evaluation.exact_match
                ),
                "f1": (
                    evaluation.f1
                ),
                "num_examples": (
                    evaluation.num_examples
                ),
                "num_correct": (
                    evaluation.num_correct
                ),
                "num_incorrect": (
                    evaluation.num_incorrect
                ),
                "average_latency": (
                    evaluation.average_latency
                ),
                "runtime_seconds": (
                    evaluation.runtime_seconds
                ),
                "total_input_tokens": (
                    evaluation.total_input_tokens
                ),
                "total_output_tokens": (
                    evaluation.total_output_tokens
                ),
                "mean_output_tokens": (
                    evaluation.mean_output_tokens
                ),
                "median_output_tokens": (
                    evaluation.median_output_tokens
                ),
                "accuracy_per_second": (
                    evaluation.accuracy_per_second
                ),
                "output_tokens_per_correct_answer": (
                    evaluation.output_tokens_per_correct_answer
                ),
                "pass_at_k": (
                    evaluation.pass_at_k
                ),
            },
            "metadata": (
                experiment.metadata
            ),
            "prompt_version": (
                experiment.metadata.get(
                    "prompt_version"
                )
            ),
            "prompt_provenance": (
                experiment.metadata.get(
                    "prompt_provenance"
                )
            ),
        }

        with path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                data,
                file,
                indent=2,
                ensure_ascii=False,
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

            writer = csv.writer(
                file
            )

            writer.writerow(
                [
                    "experiment_id",
                    "prompt_version",
                    "question_id",
                    "dataset",
                    "split",
                    "task",
                    "gold_answer",
                    "predicted_answer",
                    "correct",
                    "latency",
                    "input_tokens",
                    "output_tokens",
                    "prompting_strategy",
                    "inference_strategy",
                    "bot_similarity",
                    "bot_distillation",
                    "bot_instantiation",
                    "bot_template",
                    "metadata",
                ]
            )

            for example in experiment.examples:

                generation = (
                    example.generation
                )

                metadata = (
                    generation.metadata
                    or {}
                )

                writer.writerow(
                    [
                        experiment.metadata.get(
                            "experiment_id"
                        ),
                        experiment.metadata.get(
                            "prompt_version"
                        ),
                        example.question.id,
                        example.question.dataset,
                        example.question.split,
                        example.question.task,
                        example.question.answer,
                        generation.parsed_answer,
                        self._is_correct(
                            example.question,
                            generation,
                        ),
                        generation.latency,
                        generation.input_tokens,
                        generation.output_tokens,
                        experiment.prompting_strategy,
                        experiment.inference_strategy,
                        metadata.get(
                            "bot_similarity"
                        ),
                        metadata.get(
                            "bot_distillation"
                        ),
                        metadata.get(
                            "bot_instantiation"
                        ),
                        metadata.get(
                            "bot_template"
                        ),
                        json.dumps(
                            metadata,
                            ensure_ascii=False,
                        ),
                    ]
                )

    def _save_traces(
        self,
        experiment: ExperimentResult,
        path: Path,
    ) -> None:
        """
        Save one JSON object per evaluated example.

        The JSONL file is intended for qualitative analysis and
        reproducibility-oriented inspection of model behavior.
        """

        with path.open(
            "w",
            encoding="utf-8",
        ) as file:

            for example in experiment.examples:

                question = example.question
                generation = example.generation

                generation_metadata = (
                    generation.metadata or {}
                )

                self_consistency_metadata = {
                    key: generation_metadata[key]
                    for key in (
                        "self_consistency_num_samples",
                        "self_consistency_winning_answer",
                        "self_consistency_vote_counts",
                        "self_consistency_sample_answers",
                        "self_consistency_sample_correct",
                        "self_consistency_per_sample_input_tokens",
                        "self_consistency_per_sample_output_tokens",
                        "self_consistency_per_sample_latency",
                    )
                    if key in generation_metadata
                }

                record = {
                    "experiment_id": (
                        experiment.metadata.get(
                            "experiment_id"
                        )
                    ),
                    "prompt_version": (
                        experiment.metadata.get(
                            "prompt_version"
                        )
                    ),
                    "question_id": question.id,
                    "dataset": question.dataset,
                    "split": question.split,
                    "task": question.task,
                    "question": question.question,
                    "gold_answer": question.answer,
                    "question_metadata": question.metadata,
                    "prompt": generation.prompt,
                    "response": generation.response,
                    "reasoning_trace": generation.reasoning_trace,
                    "parsed_answer": generation.parsed_answer,
                    "correct": answers_match(
                        question.answer,
                        generation.parsed_answer,
                        question.dataset,
                    ),
                    "latency_seconds": generation.latency,
                    "input_tokens": generation.input_tokens,
                    "output_tokens": generation.output_tokens,
                    "model": experiment.model,
                    "backend": experiment.backend,
                    "prompting_strategy": (
                        experiment.prompting_strategy
                    ),
                    "inference_strategy": (
                        experiment.inference_strategy
                    ),
                    "metadata": generation_metadata,
                }

                file.write(
                    json.dumps(
                        record,
                        ensure_ascii=False,
                    )
                    + "\n"
                )