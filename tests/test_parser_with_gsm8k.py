from llm_reasoning_benchmark.data.gsm8k import GSM8KDataset
from llm_reasoning_benchmark.parsing import DefaultAnswerParser


def test_gsm8k_reference_solution():

    dataset = GSM8KDataset()

    question = dataset.load()[0]

    parser = DefaultAnswerParser()

    parsed = parser.parse(
        question.metadata["reference_solution"]
    )

    assert parsed == question.answer