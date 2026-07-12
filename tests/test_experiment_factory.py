from llm_reasoning_benchmark.config import (
    load_experiment_config,
)
from llm_reasoning_benchmark.experiments import (
    ExperimentRunner,
)
from llm_reasoning_benchmark.factories import (
    ExperimentFactory,
)


def test_factory():

    config = load_experiment_config(
        "configs/experiment.yaml",
    )

    runner = ExperimentFactory.create(
        config,
    )

    assert isinstance(
        runner,
        ExperimentRunner,
    )

    assert (
        runner.dataset.__class__.__name__
        == "GSM8KDataset"
    )

    assert (
        runner.inference_runner.prompt_strategy.name
        == "direct"
    )