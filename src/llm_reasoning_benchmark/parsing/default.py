"""
Default answer parser.
"""

from __future__ import annotations

import re

from ..answer_types import (
    MULTIPLE_CHOICE_DATASETS,
    NUMERIC_DATASETS,
    MULTIPLE_CHOICE_LETTERS,
    TRUE_FALSE_UNKNOWN_DATASETS,
    YES_NO_DATASETS,
)
from .base import AnswerParser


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

    # Explicit answer markers.
    #
    # These deliberately do not require the marker to begin a line.
    # For example:
    #
    #     Therefore, the correct answer is B.
    #     The final answer is: 15 hours.
    #
    # The capture remains line-bounded so later reasoning is not merged.
    EXPLICIT_FINAL_PATTERNS = (
        re.compile(
            r"Final\s+Answer\s*:\s*(?P<answer>.+?)\s*$",
            flags=re.IGNORECASE | re.MULTILINE,
        ),
        re.compile(
            r"The\s+final\s+answer\s+is\s*:?\s*(?P<answer>.+?)\s*$",
            flags=re.IGNORECASE | re.MULTILINE,
        ),
        re.compile(
            r"The\s+correct\s+answer\s+is\s*:?\s*(?P<answer>.+?)\s*$",
            flags=re.IGNORECASE | re.MULTILINE,
        ),
        re.compile(
            r"Correct\s+answer\s*:\s*(?P<answer>.+?)\s*$",
            flags=re.IGNORECASE | re.MULTILINE,
        ),
        re.compile(
            r"Answer\s*:\s*(?P<answer>.+?)\s*$",
            flags=re.IGNORECASE | re.MULTILINE,
        ),
        re.compile(
            r"####\s*(?P<answer>.+?)\s*$",
            flags=re.IGNORECASE | re.MULTILINE,
        ),
        # Preserve the existing "The Answer\n<answer>" convention.
        re.compile(
            r"^\s*"
            r"The\s+Answer"
            r"\s*\r?\n+"
            r"\s*(?P<answer>[^\n\r]+?)"
            r"\s*$",
            flags=re.IGNORECASE | re.MULTILINE,
        ),
    )

    # Numeric token supporting comma grouping.
    #
    # Examples:
    #   42
    #   -42
    #   42.5
    #   1,234
    #   1,234.50
    NUMBER_PATTERN = re.compile(
        r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
    )

    # A numeric expression that is safe to treat as a terminal answer.
    #
    # It permits:
    #   40
    #   $930
    #   1.5 hours
    #   3430 dollars
    #   c = -80
    #   x = 13
    #   228.3 centimeters
    #
    # It intentionally does NOT permit arithmetic such as:
    #   4 * 12
    #   452 / 1.05
    #   3 + 5 + 7
    #
    # Thus this is still not an expression evaluator.
    TERMINAL_NUMERIC_PATTERN = re.compile(
        r"^\s*"
        r"(?:[`*_~]+\s*)?"
        r"(?:[$€£]\s*)?"
        r"(?:[A-Za-z_]\w*\s*=\s*)?"
        r"(?P<number>-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
        r"(?:\s+[A-Za-z%][A-Za-z0-9%/\-]*(?:\s+[A-Za-z%][A-Za-z0-9%/\-]*)*)?"
        r"\s*[`*_~.,;:!?]*\s*$",
        flags=re.IGNORECASE,
    )

    # Matches step-heading numbers ("Step 10:", "## Step 15:").
    STEP_HEADING_PATTERN = re.compile(
        r"^\s*#{0,6}\s*step\s+\d+\s*:?.*$",
        flags=re.IGNORECASE | re.MULTILINE,
    )

    # Cues that make a final natural-language line plausibly answer-like.
    #
    # This is only used on the LAST non-empty line after all stronger
    # extraction methods have failed.
    TERMINAL_ANSWER_CUE_PATTERN = re.compile(
        r"\b(?:"
        r"answer|"
        r"result|"
        r"therefore|"
        r"thus|"
        r"hence|"
        r"final|"
        r"value|"
        r"total|"
        r"amount|"
        r"number|"
        r"equals?|"
        r"comes?\s+to|"
        r"should\s+be|"
        r"will\s+take|"
        r"are\s+left|"
        r"remaining|"
        r"is|"
        r"are"
        r")\b",
        flags=re.IGNORECASE,
    )

    TERMINAL_UNIT_PATTERN = re.compile(
        r"(?:[$€£]\s*NUMBER|"
        r"NUMBER\s+(?:dollars?|cents?|hours?|minutes?|seconds?|"
        r"miles?|yards?|feet|inches?|cm|centimeters?|meters?|"
        r"kg|grams?|students?|people|pieces?|crabs?|candles?|cups?|plates?))",
        flags=re.IGNORECASE,
    ).pattern.replace("NUMBER", r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")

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
        
        self.dataset = (dataset or "").strip().lower()

        self.valid_letters = (
            valid_letters
            or MULTIPLE_CHOICE_LETTERS.get(self.dataset, "ABCDE")
        ).upper()

        self._letter_pattern = re.compile(
            rf"\b([{self.valid_letters}])\b"
        )

    @staticmethod
    def _normalize_numeric_token(token: str) -> str:
        return (
            token.replace(",", "")
            .replace("$", "")
            .replace("€", "")
            .replace("£", "")
            .strip()
        )

    # ------------------------------------------------------------------
    # Generic numeric helpers
    # ------------------------------------------------------------------

    def _extract_numeric_answer(self, text: str) -> str | None:
        stripped = text.strip()
        normalized = self._normalize_numeric_token(stripped)

        if re.fullmatch(r"-?\d+(?:\.\d+)?", normalized):
            return normalized

        match = self.TERMINAL_NUMERIC_PATTERN.fullmatch(stripped)
        if match:
            return self._normalize_numeric_token(match.group("number"))

        return None

    def _extract_terminal_numeric_line(
            self, line: str
    ) -> str | None:
        
        candidate = line.strip()

        if not candidate:
            return None

        if self.STEP_HEADING_PATTERN.match(candidate):
            return None

        numbers = self.NUMBER_PATTERN.findall(candidate)

        if len(numbers) != 1:
            return None

        # Reject arithmetic, comparisons, and multi-expression procedures.
        if re.search(r"[+*/^<>]", candidate):
            return None

        # Permit a terminal simple assignment such as x = 13, but reject
        # equations involving multiple numeric quantities.
        if "=" in candidate and not re.fullmatch(
            r"\s*[A-Za-z_]\w*\s*=\s*"
            r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
            r"(?:\s+[A-Za-z%][A-Za-z0-9%/\-]*)?\s*[.!]?\s*",
            candidate,

        ):

            return None

        number = numbers[0].replace(",", "")

        # Fully numeric/currency/measurement terminals are unambiguous.
        if re.fullmatch(
            r"\s*(?:[$€£]\s*)?-?\d+(?:\.\d+)?\s*[A-Za-z%][A-Za-z0-9%/\-]*(?:\s+[A-Za-z%][A-Za-z0-9%/\-]*)*\s*[.!]?\s*",
            candidate,
        ):
            return number

        if self.TERMINAL_ANSWER_CUE_PATTERN.search(candidate):

            return number

        if re.search(
            r"(?:[$€£]\s*|\b(?:dollars?|cents?|hours?|minutes?|seconds?|"
            r"miles?|yards?|feet|inches?|cm|centimeters?|meters?|"
            r"kg|grams?|students?|people|pieces?|crabs?|candles?|cups?|plates?)\b)",
            candidate,
            flags=re.IGNORECASE,
        ):
            return number

        return None

    # ------------------------------------------------------------------
    # Explicit answer extraction
    # ------------------------------------------------------------------

    def _extract_explicit_final_answer(
        self,
        response: str,
    ) -> tuple[bool, str | None]:
        
        matches = []

        for pattern in self.EXPLICIT_FINAL_PATTERNS:

            matches.extend(pattern.finditer(response))

        if not matches:
            return False, None

        match = max(matches, key=lambda item: item.start())

        answer = match.group("answer").strip()

        if self.dataset in MULTIPLE_CHOICE_DATASETS:

            return True, self._extract_letter(answer)

        if self.dataset in YES_NO_DATASETS:

            found = self.YES_NO_PATTERN.search(answer)

            return True, found.group(1).lower() if found else None

        if self.dataset in TRUE_FALSE_UNKNOWN_DATASETS:

            found = self.TRUE_FALSE_UNKNOWN_PATTERN.search(answer)

            return True, found.group(1).capitalize() if found else None

        # Explicit marker is authoritative. If its payload is malformed,
        # do not fall back to an unrelated number elsewhere in the trace.
        
        return True, self._extract_numeric_answer(answer)

    # ------------------------------------------------------------------
    # Boxed answer extraction
    # ------------------------------------------------------------------

    def _extract_boxed_answer(
        self,
        response: str,
    ) -> tuple[bool, str | None]:
        marker_positions = []

        for marker in (r"\boxed", "boxed"):
            start = 0
            while True:
                position = response.find(marker, start)
                if position == -1:
                    break

                before_ok = (
                    position == 0
                    or not response[position - 1].isalnum()
                )
                after_position = position + len(marker)
                after_ok = (
                    after_position >= len(response)
                    or not response[after_position].isalnum()
                )

                if before_ok and after_ok:
                    marker_positions.append(position)

                start = after_position

        if not marker_positions:
            return False, None

        marker_position = max(marker_positions)
        marker_length = (
            len(r"\boxed")
            if response.startswith(r"\boxed", marker_position)
            else len("boxed")
        )
        remainder = response[marker_position + marker_length:].lstrip()

        if not remainder.startswith("{"):
            return True, None

        depth = 0
        closing_index = None
        for index, char in enumerate(remainder):
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    closing_index = index
                    break

        if closing_index is None:
            return True, None

        content = remainder[1:closing_index].strip().strip("$").strip()
        if not content:
            return True, None

        if self.dataset in MULTIPLE_CHOICE_DATASETS:
            return True, self._extract_letter(content)

        if self.dataset in YES_NO_DATASETS:
            found = self.YES_NO_PATTERN.search(content)
            return True, found.group(1).lower() if found else None

        if self.dataset in TRUE_FALSE_UNKNOWN_DATASETS:
            found = self.TRUE_FALSE_UNKNOWN_PATTERN.search(content)
            return True, found.group(1).capitalize() if found else None

        return True, self._extract_numeric_answer(content)

    # ------------------------------------------------------------------
    # Main parser
    # ------------------------------------------------------------------

    def parse(
            self, 
            response: str
    ) -> str | None:

        response = response.strip()

        if not response:
            return None

        boxed_found, boxed_answer = self._extract_boxed_answer(response)

        if boxed_found:
            return boxed_answer

        explicit_found, explicit_answer = self._extract_explicit_final_answer(response)

        if explicit_found:
            return explicit_answer

        if self.dataset in MULTIPLE_CHOICE_DATASETS:
            return self._parse_multiple_choice(response)

        if self.dataset in YES_NO_DATASETS:
            return self._parse_yes_no(response)

        if self.dataset in TRUE_FALSE_UNKNOWN_DATASETS:
            return self._parse_true_false_unknown(response)

        return self._parse_numeric(response)

    # ------------------------------------------------------------------
    # Numeric parsing
    # ------------------------------------------------------------------

    def _extract_number(
            self, 
            text: str
    ) -> str | None:

        match = self.NUMBER_PATTERN.search(text)
        if not match:
            return None

        return match.group(0).replace(",", "")

    def _parse_numeric(
            self, 
            response: str
    ) -> str | None:

        bare = response.strip()

        bare_normalized = self._normalize_numeric_token(bare)

        if re.fullmatch(r"-?\d+(?:\.\d+)?", bare_normalized):
            return bare_normalized

        # Do not scan the whole reasoning trace. Only the final non-empty
        # line is eligible for natural-language terminal extraction.
        non_empty_lines = [
            line.strip()
            for line in response.splitlines()
            if line.strip()
        ]

        if not non_empty_lines:
            return None

        return self._extract_terminal_numeric_line(non_empty_lines[-1])
    # ------------------------------------------------------------------
    # Multiple choice
    # ------------------------------------------------------------------

    def _parse_multiple_choice(self, response: str) -> str | None:

        bare = response.strip().strip("().: \t\n")

        if len(bare) == 1 and bare.upper() in self.valid_letters:
            return bare.upper()

        return None
    
    def _extract_letter(
            self, 
            text: str
    ) -> str | None:

        normalized = (
            text.strip()
            .replace(r"\boxed", "")
            .replace("$", "")
            .strip()
        )

        leading_match = re.match(
            r"^[\s(\[\{]*([A-Z])(?=[\s.)\]}:,]|$)",
            normalized,
            flags=re.IGNORECASE,
        )

        if leading_match:
            letter = leading_match.group(1).upper()

            return letter if letter in self.valid_letters else None

        match = self._letter_pattern.search(normalized.upper())

        return match.group(1) if match else None
    # ------------------------------------------------------------------
    # Yes/No
    # ------------------------------------------------------------------

    def _parse_yes_no(
            self,
            response: str
    ) -> str | None:

        matches = self.YES_NO_PATTERN.findall(response)

        return matches[-1].lower() if matches else None

    # ------------------------------------------------------------------
    # True / False / Unknown
    # ------------------------------------------------------------------

    def _parse_true_false_unknown(
            self,
            response: str
    ) -> str | None:

        matches = self.TRUE_FALSE_UNKNOWN_PATTERN.findall(response)

        return matches[-1].capitalize() if matches else None