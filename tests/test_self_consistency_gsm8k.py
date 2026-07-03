from llm_reasoning_benchmark.data.gsm8k import GSM8KDataset


def test_gsm8k_first_question():

    dataset = GSM8KDataset()

    questions = dataset.load()

    question = questions[0]

    assert isinstance(question.question, str)

    assert len(question.question) > 0

    assert question.answer is not None