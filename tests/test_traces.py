import json

from llm_reasoning_benchmark.experiments.experiment_example import (
    ExperimentExample,
)
from llm_reasoning_benchmark.experiments.experiment_result import (
    ExperimentResult,
)
from llm_reasoning_benchmark.models import GenerationResult
from llm_reasoning_benchmark.data.question import Question
from llm_reasoning_benchmark.evaluation import Evaluator
from llm_reasoning_benchmark.io.serializer import ResultSerializer


def make_experiment():
    question = Question(
        id="q1",
        dataset="fake",
        split="test",
        task="reasoning",
        question="What is 2 + 2?",
        answer="4",
    )

    generation = GenerationResult(
        prompt="Solve the problem.",
        response="The answer is 4.",
        parsed_answer="4",
        reasoning_trace=(
            "We compute 2 + 2 and obtain 4."
        ),
        input_tokens=5,
        output_tokens=8,
        latency=0.2,
    )

    experiment = ExperimentResult(
        dataset="fake",
        split="test",
        model="fake-model",
        backend="transformers",
        prompting_strategy="chain_of_thought",
        inference_strategy="single",
    )

    experiment.add(
        ExperimentExample(
            question=question,
            generation=generation,
        )
    )

    experiment.runtime_seconds = 0.2

    return experiment


def test_traces_jsonl_contains_one_record_per_example(
    tmp_path,
):
    experiment = make_experiment()

    evaluation = Evaluator().evaluate(
        experiment
    )

    ResultSerializer().save(
        experiment,
        evaluation,
        tmp_path,
    )

    traces_path = tmp_path / "traces.jsonl"

    assert traces_path.exists()

    lines = [
        line
        for line in traces_path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    assert len(lines) == experiment.num_examples

    record = json.loads(lines[0])

    assert record["question_id"] == "q1"
    assert record["dataset"] == "fake"
    assert record["model"] == "fake-model"

    assert (
        record["reasoning_trace"]
        == "We compute 2 + 2 and obtain 4."
    )

def test_traces_jsonl_handles_missing_reasoning_trace(
    tmp_path,
):
    experiment = make_experiment()

    experiment.examples[0].generation.reasoning_trace = None

    evaluation = Evaluator().evaluate(
        experiment
    )

    ResultSerializer().save(
        experiment,
        evaluation,
        tmp_path,
    )

    traces_path = tmp_path / "traces.jsonl"

    lines = traces_path.read_text(
        encoding="utf-8"
    ).splitlines()

    record = json.loads(lines[0])

    assert record["reasoning_trace"] is None