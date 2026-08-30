from llm_reasoning_benchmark.parsing import DefaultAnswerParser


def test_parse_explicit_answer_with_units():

    parser = DefaultAnswerParser(
        dataset="gsm_plus"
    )

    assert (
        parser.parse(
            "The final answer is: 15 hours."
        )
        == "15"
    )


def test_parse_terminal_natural_language_numeric_answer():

    parser = DefaultAnswerParser(
        dataset="gsm_plus"
    )

    assert (
        parser.parse(
            "It will take them 90 hours to complete the puzzle."
        )
        == "90"
    )


def test_parse_terminal_natural_language_currency_answer():

    parser = DefaultAnswerParser(
        dataset="gsm_plus"
    )

    assert (
        parser.parse(
            "Therefore, they have $3430 dollars left."
        )
        == "3430"
    )


def test_parse_boxed_numeric_answer_with_units():

    parser = DefaultAnswerParser(
        dataset="gsm_plus"
    )

    assert (
        parser.parse(
            r"\boxed{1.5 hours}"
        )
        == "1.5"
    )


def test_parse_boxed_assignment_numeric_answer():

    parser = DefaultAnswerParser(
        dataset="math"
    )

    assert (
        parser.parse(
            r"\boxed{c = -80}"
        )
        == "-80"
    )


def test_parse_malformed_explicit_numeric_answer_returns_none():

    parser = DefaultAnswerParser(
        dataset="math"
    )

    assert (
        parser.parse(
            "The final answer is: **"
        )
        is None
    )


def test_do_not_extract_intermediate_number_from_reasoning():

    parser = DefaultAnswerParser(
        dataset="math"
    )

    assert (
        parser.parse(
            """
            Step 1: Compute 452 / 1.05.
            Step 2: Continue the calculation.
            Step 3:
            """
        )
        is None
    )


def test_parse_last_line_with_single_terminal_number():

    parser = DefaultAnswerParser(
        dataset="gsm_plus"
    )

    assert (
        parser.parse(
            """
            We compute the distance first.
            The answer is 900 miles.
            """
        )
        == "900"
    )


def test_do_not_extract_multiple_numbers_from_terminal_reasoning_line():

    parser = DefaultAnswerParser(
        dataset="gsm_plus"
    )

    assert (
        parser.parse(
            """
            We compare 12 and 8 and obtain the result.
            """
        )
        is None
    )