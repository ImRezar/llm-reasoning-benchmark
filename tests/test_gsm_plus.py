from llm_reasoning_benchmark.data import GSMPlusDataset


def test_loader():

    dataset = GSMPlusDataset()

    questions = dataset.sample(5)

    assert len(questions) == 5

    assert questions[0].dataset == "gsm_plus"

    assert questions[0].task == "mathematical_reasoning"