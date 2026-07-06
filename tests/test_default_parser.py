from llm_reasoning_benchmark.parsing import DefaultAnswerParser


def test_parse_final_answer():

    parser = DefaultAnswerParser()

    text = (
        "Reasoning...\n"
        "Final Answer: 42"
    )

    assert parser.parse(text) == "42"


def test_parse_hash_answer():

    parser = DefaultAnswerParser()

    text = (
        "Reasoning...\n"
        "#### 19"
    )

    assert parser.parse(text) == "19"


def test_parse_answer():

    parser = DefaultAnswerParser()

    text = (
        "Some reasoning.\n"
        "Answer: Berlin"
    )

    assert parser.parse(text) == "Berlin"


def test_missing_answer():

    parser = DefaultAnswerParser()

    assert parser.parse("Hello") is None