import json

from llm_reasoning_benchmark.evaluation import Evaluator
from llm_reasoning_benchmark.io.serializer import ResultSerializer

from tests.test_traces import (
    make_experiment,
)


def test_serializer_creates_complete_experiment_artifact(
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

    expected_files = {
        "experiment.json",
        "evaluation.json",
        "predictions.csv",
        "traces.jsonl",
    }

    actual_files = {
        path.name
        for path in tmp_path.iterdir()
    }

    assert expected_files.issubset(
        actual_files
    )


def test_evaluation_json_is_valid(tmp_path):
    experiment = make_experiment()

    evaluation = Evaluator().evaluate(
        experiment
    )

    ResultSerializer().save(
        experiment,
        evaluation,
        tmp_path,
    )

    data = json.loads(
        (
            tmp_path / "evaluation.json"
        ).read_text(
            encoding="utf-8"
        )
    )

    assert "metrics" in data
    assert "generation" in data
    assert "metadata" in data

    assert data["metrics"]["num_examples"] == 1