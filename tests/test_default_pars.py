from __future__ import annotations
from llm_reasoning_benchmark.parsing import DefaultAnswerParser

def test_parse_plain_boxed_numeric():

    parser = DefaultAnswerParser(
        dataset="gsm8k"
    )

    assert (
        parser.parse(
            r"\boxed{900}"
        )
        == "900"
    )


def test_parse_boxed_numeric_with_math_delimiters():

    parser = DefaultAnswerParser(
        dataset="gsm8k"
    )

    assert (
        parser.parse(
            r"$\boxed{0.75}$"
        )
        == "0.75"
    )


def test_parse_plain_text_boxed_numeric():

    parser = DefaultAnswerParser(
        dataset="gsm8k"
    )

    assert (
        parser.parse(
            "Boxed answer:\n\nboxed{430}"
        )
        == "430"
    )


def test_parse_boxed_currency():

    parser = DefaultAnswerParser(
        dataset="gsm_plus"
    )

    assert (
        parser.parse(
            r"\boxed{$12}"
        )
        == "12"
    )


def test_parse_boxed_comma_grouped_number():

    parser = DefaultAnswerParser(
        dataset="gsm8k"
    )

    assert (
        parser.parse(
            r"\boxed{1,234.5}"
        )
        == "1234.5"
    )


def test_do_not_extract_number_from_boxed_expression():

    parser = DefaultAnswerParser(
        dataset="gsm8k"
    )

    assert (
        parser.parse(
            r"\boxed{452 * (1 + 0.05)^2}"
        )
        is None
    )