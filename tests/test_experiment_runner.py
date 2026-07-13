from llm_reasoning_benchmark.data import GSM8KDataset
from llm_reasoning_benchmark.inference import (
    SingleInferenceRunner,
)
from llm_reasoning_benchmark.models import (
    GenerationConfig,
    TransformersModel,
)
from llm_reasoning_benchmark.prompting import (
    DirectPrompt,
)
from llm_reasoning_benchmark.experiments import (
    ExperimentRunner,
)


def test_runner_executes_dataset():

    dataset = GSM8KDataset()

    dataset.load()

    dataset._questions = dataset.sample(1)

    model = TransformersModel(
        "sshleifer/tiny-gpt2",
    )

    runner = SingleInferenceRunner(
        model=model,
        prompt_strategy=DirectPrompt(),
        config=GenerationConfig(
            max_new_tokens=10,
        ),
    )

    experiment = ExperimentRunner(
        dataset,
        runner,
    )

    result = experiment.run()

    assert len(result.examples) == 1
    
    assert (
        result.examples[0].question.dataset == 'gsm8k'
    )

    assert (
    result.examples[0].generation
    is not None
    )

    assert result.runtime_seconds >= 0

def test_run_subset():
    dataset = GSM8KDataset()
    dataset.load()

    model = TransformersModel("sshleifer/tiny-gpt2")

    runner = SingleInferenceRunner(
        model=model,
        prompt_strategy=DirectPrompt(),
        config=GenerationConfig(max_new_tokens=10),
    )

    runner = ExperimentRunner(dataset, runner)

    questions = runner.dataset.sample(10)

    result = runner.run(
        questions=questions,
    )

    assert result.num_examples == 10