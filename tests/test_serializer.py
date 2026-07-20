import json

from llm_reasoning_benchmark.data import Question
from llm_reasoning_benchmark.evaluation import EvaluationResult
from llm_reasoning_benchmark.experiments import (
    ExperimentExample,
    ExperimentResult,
)
import csv
from llm_reasoning_benchmark.io import ResultSerializer
from llm_reasoning_benchmark.models import GenerationResult


def build_experiment():

    experiment = ExperimentResult(
        dataset="gsm8k",
        split="test",
        model="dummy",
        backend="dummy",
        prompting_strategy="direct",
        inference_strategy="single",
    )

    question = Question(
        id="1",
        dataset="gsm8k",
        split="test",
        task="math",
        question="2+2",
        answer="4",
    )

    generation = GenerationResult(
        prompt="",
        response="",
        parsed_answer="4",
    )

    experiment.add(
        ExperimentExample(
            question=question,
            generation=generation,
        )
    )

    experiment.runtime_seconds = 1.5

    return experiment


def test_serializer(tmp_path):

    experiment = build_experiment()

    evaluation = EvaluationResult(
        accuracy=1.0,
        exact_match=1.0,
        num_examples=1,
        num_correct=1,
        num_incorrect=0,
        runtime_seconds=1.5,
        average_latency=1.5,
        total_input_tokens=0,
        total_output_tokens=0,
        mean_output_tokens=0.0,
        median_output_tokens=0.0,
        f1=1.0,
        accuracy_per_second=1.0 / 1.5,
        output_tokens_per_correct_answer=0.0,
        pass_at_k=1.0,
    )

    ResultSerializer().save(
        experiment,
        evaluation,
        tmp_path,
    )

    assert (tmp_path / "experiment.json").exists()

    assert (tmp_path / "evaluation.json").exists()

    assert (tmp_path / "predictions.csv").exists()

    with (tmp_path / "evaluation.json").open(
        encoding="utf-8",
    ) as file:

        data = json.load(file)

    assert data["accuracy"] == 1.0

    assert data["f1"] == 1.0

    assert "accuracy_per_second" in data

    assert "accuracy_per_second" in data

    assert "output_tokens_correct_answer" in data

    assert "output_tokens_per_correct_answer" in data

    assert data["total_input_tokens"] == 0

    assert data["total_output_tokens"] == 0

    assert data["mean_output_tokens"] == 0.0

    assert data["median_output_tokens"] == 0.0

    assert data["pass_at_k"] == 1.0

    with (tmp_path / "predictions.csv").open(
    newline="",
    encoding="utf-8",
) as file:

        reader = csv.DictReader(file)

        row = next(reader)

    