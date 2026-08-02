from llm_reasoning_benchmark.data import MathDataset


def test_loader():

    dataset = MathDataset()

    questions = dataset.sample(5)

    assert len(questions) == 5

    assert questions[0].dataset == "math"

    assert questions[0].task == "mathematical_reasoning"