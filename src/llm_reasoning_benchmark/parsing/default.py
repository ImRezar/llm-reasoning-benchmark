"""
Default answer parser.
"""

from __future__ import annotations

import re

from .base import AnswerParser


# Canonical dataset name -> answer format. A dataset's `task` field is
# NOT a reliable routing key here: "logical_reasoning" covers both
# ReClor/LogiQA2 (MCQ letters) and ProofWriter (True/False/Unknown),
# and "commonsense_reasoning" covers both CommonsenseQA (MCQ letters)
# and StrategyQA/CSQA2 (yes/no). Routing must be per-dataset.
NUMERIC_DATASETS = {"gsm8k", "gsm_plus", "math"}
MULTIPLE_CHOICE_DATASETS = {"reclor", "logicqa2", "commonsenseqa"}
YES_NO_DATASETS = {"strategyqa", "csqa2"}
TRUE_FALSE_UNKNOWN_DATASETS = {"proofwriter"}

# Valid choice letters per MCQ dataset (ReClor/LogiQA2 are 4-choice,
# CommonsenseQA is 5-choice). Restricting the letter range reduces
# false positives from stray capital letters in the reasoning trace.
MULTIPLE_CHOICE_LETTERS = {
    "reclor": "ABCD",
    "logicqa2": "ABCD",
    "commonsenseqa": "ABCDE",
}


class DefaultAnswerParser(AnswerParser):
    """
    Dataset-aware parser for reasoning benchmarks.

    Constructed with the canonical dataset name (question.dataset) so
    it knows which answer format to extract -- a number, an MCQ
    letter, yes/no, or True/False/Unknown. Every experiment's
    questions come from a single dataset (see ExperimentConfig), so
    one parser instance per experiment is sufficient; there's no need
    to pass dataset context on every parse() call.
    """

    FINAL_PATTERNS = (
        r"Final\s*Answer\s*:\s*(.+)",
        r"Answer\s*:\s*(.+)",
        r"####\s*(.+)",
        r"The answer is\s*(.+)",
        r"The final answer is\s*(.+)",
    )

    # Matches comma-grouped integers/decimals (e.g. "1,234.5"), unlike
    # the previous \d+(?:\.\d+)? pattern which stopped at the first
    # comma and would have silently truncated any answer >= 1000.
    NUMBER_PATTERN = re.compile(
        r"-?[\d,]*\d(?:\.\d+)?"
    )

    YES_NO_PATTERN = re.compile(
        r"\b(yes|no)\b",
        flags=re.IGNORECASE,
    )

    TRUE_FALSE_UNKNOWN_PATTERN = re.compile(
        r"\b(true|false|unknown)\b",
        flags=re.IGNORECASE,
    )

    def __init__(
        self,
        dataset: str,
        valid_letters: str | None = None,
    ) -> None:
        """
        dataset: canonical dataset name (e.g. "gsm8k", "reclor",
        "csqa2", ...) -- typically question.dataset from the first
        selected question in the experiment.

        valid_letters: override the MCQ letter range for this
        dataset. Only used for multiple-choice datasets; defaults to
        MULTIPLE_CHOICE_LETTERS[dataset] if not given.
        """

        self.dataset = (dataset or "").strip().lower()

        self.valid_letters = (
            valid_letters
            or MULTIPLE_CHOICE_LETTERS.get(self.dataset, "ABCDE")
        ).upper()

        self._letter_pattern = re.compile(
            rf"\b([{self.valid_letters}])\b"
        )

    def parse(
        self,
        response: str,
    ) -> str | None:

        response = response.strip()

        if self.dataset in MULTIPLE_CHOICE_DATASETS:
            return self._parse_multiple_choice(response)

        if self.dataset in YES_NO_DATASETS:
            return self._parse_yes_no(response)

        if self.dataset in TRUE_FALSE_UNKNOWN_DATASETS:
            return self._parse_true_false_unknown(response)

        # NUMERIC_DATASETS, and the fallback for any dataset not yet
        # in one of the sets above -- matches the original parser's
        # behavior, so unrecognized datasets degrade gracefully
        # rather than silently returning None for everything.
        return self._parse_numeric(response)

    # ------------------------------------------------------------------
    # Numeric (GSM8K, GSM-Plus, MATH)
    # ------------------------------------------------------------------

    def _extract_number(
        self,
        text: str,
    ) -> str | None:

        match = self.NUMBER_PATTERN.search(text)

        if not match:
            return None

        return match.group(0).replace(",", "")

    def _parse_numeric(
        self,
        response: str,
    ) -> str | None:

        #
        # First try explicit answer formats.
        #

        for pattern in self.FINAL_PATTERNS:

            match = re.search(
                pattern,
                response,
                flags=re.IGNORECASE,
            )

            if match:

                answer = match.group(1).strip()

                number = self._extract_number(answer)

                if number is not None:
                    return number

                return answer

        #
        # If the whole response is just a number, return it.
        #

        stripped_for_fullmatch = response.replace(",", "")

        if re.fullmatch(
            r"-?\d+(?:\.\d+)?",
            stripped_for_fullmatch,
        ):
            return stripped_for_fullmatch

        #
        # Otherwise return the LAST number appearing in the response.
        #

        numbers = self.NUMBER_PATTERN.findall(response)

        if numbers:
            return numbers[-1].replace(",", "")

        return None

    # ------------------------------------------------------------------
    # Multiple choice (ReClor, LogiQA2, CommonsenseQA)
    # ------------------------------------------------------------------

    def _parse_multiple_choice(
        self,
        response: str,
    ) -> str | None:

        #
        # First try explicit answer formats, same prefixes as the
        # numeric parser, but extracting a letter instead of a number.
        #

        for pattern in self.FINAL_PATTERNS:

            match = re.search(
                pattern,
                response,
                flags=re.IGNORECASE,
            )

            if match:

                answer = match.group(1).strip()

                letter = self._extract_letter(answer)

                if letter is not None:
                    return letter

        #
        # If the whole response is just a letter (optionally wrapped
        # in parentheses/punctuation, e.g. "(B)", "B.", "B"), return
        # it directly.
        #

        bare = response.strip().strip("().: \t\n")

        if (
            len(bare) == 1
            and bare.upper() in self.valid_letters
        ):
            return bare.upper()

        #
        # Otherwise return the LAST standalone valid letter appearing
        # in the response (mirrors the numeric parser's "last number"
        # fallback).
        #

        letters = self._letter_pattern.findall(response.upper())

        if letters:
            return letters[-1]

        return None

    def _extract_letter(
        self,
        text: str,
    ) -> str | None:

        text = text.strip()

        # "(B)" / "B." / "B)" / "B" immediately at the start of the
        # captured text is the strongest signal.
        leading = text.strip("().: \t\n")[:1].upper()

        if leading in self.valid_letters:
            return leading

        match = self._letter_pattern.search(text.upper())

        if match:
            return match.group(1)

        return None

    # ------------------------------------------------------------------
    # Yes/No (StrategyQA, CSQA2)
    # ------------------------------------------------------------------

    def _parse_yes_no(
        self,
        response: str,
    ) -> str | None:

        for pattern in self.FINAL_PATTERNS:

            match = re.search(
                pattern,
                response,
                flags=re.IGNORECASE,
            )

            if match:

                yes_no = self.YES_NO_PATTERN.search(
                    match.group(1)
                )

                if yes_no:
                    return yes_no.group(1).lower()

        matches = self.YES_NO_PATTERN.findall(response)

        if matches:
            return matches[-1].lower()

        return None

    # ------------------------------------------------------------------
    # True / False / Unknown (ProofWriter)
    # ------------------------------------------------------------------

    def _parse_true_false_unknown(
        self,
        response: str,
    ) -> str | None:

        for pattern in self.FINAL_PATTERNS:

            match = re.search(
                pattern,
                response,
                flags=re.IGNORECASE,
            )

            if match:

                tfu = self.TRUE_FALSE_UNKNOWN_PATTERN.search(
                    match.group(1)
                )

                if tfu:
                    return tfu.group(1).capitalize()

        matches = self.TRUE_FALSE_UNKNOWN_PATTERN.findall(response)

        if matches:
            return matches[-1].capitalize()

        return None
