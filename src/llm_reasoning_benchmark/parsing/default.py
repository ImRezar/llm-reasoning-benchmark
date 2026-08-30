"""
Default answer parser.
"""

from __future__ import annotations

import re

from ..answer_types import (
    MULTIPLE_CHOICE_DATASETS,
    MULTIPLE_CHOICE_LETTERS,
    NUMERIC_DATASETS,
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
        r"(?:[`*_~]+)?"
        r"(?:"
        r"[$€£]\s*"
        r")?"
        r"(?:"
        r"[A-Za-z_]\w*\s*=\s*"
        r")?"
        r"(?P<number>-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
        r"(?:"
        r"\s+"
        r"[A-Za-z%][A-Za-z0-9%/\-]*(?:\s+[A-Za-z%][A-Za-z0-9%/\-]*)*"
        r")?"
        r"\s*[`*_~.,;:!?]*"
        r"\s*$",
        flags=re.IGNORECASE,
    )

    # Matches step-heading numbers ("Step 10:", "## Step 15:").
    STEP_HEADING_PATTERN = re.compile(
        r"^\s*#{0,6}\s*step\s+\d+\s*:?",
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

        self.dataset = (
            dataset or ""
        ).strip().lower()

        self.valid_letters = (
            valid_letters
            or MULTIPLE_CHOICE_LETTERS.get(
                self.dataset,
                "ABCDE",
            )
        ).upper()

        self._letter_pattern = re.compile(
            rf"\b([{self.valid_letters}])\b"
        )

    # ------------------------------------------------------------------
    # Generic numeric helpers
    # ------------------------------------------------------------------

    def _extract_numeric_answer(
        self,
        text: str,
    ) -> str | None:
        """
        Extract a numeric answer from a terminal answer expression.

        Accepted examples:

            42
            -42
            42.5
            1,234
            1,234.5
            $12
            $1,234.50
            15 hours
            228.3 centimeters
            c = -80

        Rejected examples:

            452 / 1.05
            4 * 12
            3 + 5 + 7

        This method never evaluates symbolic arithmetic.
        """

        normalized = (
            text
            .strip()
            .replace(",", "")
        )

        # Remove surrounding currency notation.
        normalized = (
            normalized
            .replace("$", "")
            .replace("€", "")
            .replace("£", "")
            .strip()
        )

        # First: a pure numeric answer.
        if re.fullmatch(
            r"-?\d+(?:\.\d+)?",
            normalized,
        ):
            return normalized

        # Second: a terminal answer expression containing one number.
        #
        # The regex is intentionally restrictive and excludes arithmetic
        # operators, fractions, and other symbolic expressions.
        match = self.TERMINAL_NUMERIC_PATTERN.fullmatch(
            text.strip()
        )

        if match:
            return (
                match.group("number")
                .replace(",", "")
            )

        return None

    def _extract_terminal_numeric_line(
        self,
        line: str,
    ) -> str | None:
        """
        Extract a numeric answer from a final natural-language line.

        This method is deliberately applied ONLY to the final non-empty
        line after stronger extraction methods have failed.

        Examples accepted:

            It will take them 90 hours to complete the puzzle.
            Therefore, they have $3430 dollars left.
            The answer should be 40.
            They are left with 273 yards.

        A line containing multiple numbers is rejected because it is much
        more likely to contain intermediate reasoning.
        """

        candidate = line.strip()

        if not candidate:
            return None

        if self.STEP_HEADING_PATTERN.match(candidate):
            return None

        numbers = self.NUMBER_PATTERN.findall(
            candidate
        )

        # A terminal natural-language answer must contain exactly one
        # numeric value. This prevents lines such as:
        #
        #     12 + 8 = 20
        #     4 packs of 5 candles cost $12
        #
        # from being interpreted as final answers.
        if len(numbers) != 1:
            return None

        # Reject obvious arithmetic/procedural lines.
        #
        # A simple assignment such as:
        #
        #     x = 13
        #
        # is allowed because it can represent a terminal answer.
        if re.search(
            r"[+*/^<>]",
            candidate,
        ):
            return None

        if "=" in candidate:
            if not re.fullmatch(
                r"\s*(?:[A-Za-z_]\w*)\s*=\s*"
                r"-?(?:\d{1,3}(?:,\d{3})+|\d+)"
                r"(?:\.\d+)?"
                r"(?:\s+[A-Za-z%][A-Za-z0-9%/\-]*)*"
                r"\s*[.!]?\s*",
                candidate,
            ):
                return None

        # Normalize the one numeric token directly.
        #
        # At this point it is safe to return the token because:
        #   - exactly one number occurs on the terminal line;
        #   - arithmetic expressions have already been rejected;
        #   - this method is only called on the LAST non-empty line.
        terminal_number = numbers[0].replace(
            ",",
            "",
        )

        # Bare numeric responses are already handled by _parse_numeric(),
        # but accepting them here is harmless and keeps this helper robust.
        if re.fullmatch(
            r"-?\d+(?:\.\d+)?",
            terminal_number,
        ):
            return terminal_number

        # A natural-language terminal answer needs an answer-like cue.
        if self.TERMINAL_ANSWER_CUE_PATTERN.search(
            candidate
        ):
            return terminal_number

        # Currency/measurement lines such as "$3430" or "3430 dollars"
        # should also be accepted when they are otherwise unambiguous.
        if re.search(
            r"[$€£]\s*" + re.escape(numbers[0])
            + r"|\b"
            + re.escape(numbers[0])
            + r"\s+"
            r"(?:dollars?|cents?|"
            r"hours?|minutes?|seconds?|"
            r"miles?|yards?|feet|inches?|"
            r"cm|centimeters?|meters?|"
            r"kg|grams?|"
            r"students?|people|pieces?|"
            r"crabs?|candles?|cups?|plates?)"
            r"\b",
            candidate,
            flags=re.IGNORECASE,
        ):
            return terminal_number

        return None

    # ------------------------------------------------------------------
    # Explicit answer extraction
    # ------------------------------------------------------------------

    def _extract_explicit_final_answer(
        self,
        response: str,
    ) -> tuple[bool, str | None]:
        """
        Extract an explicitly stated final answer.

        Returns:
            (True, answer):
                An explicit final-answer marker was found.
                ``answer`` is the parsed answer, or None if the
                marker was present but its answer could not be parsed.

            (False, None):
                No explicit final-answer marker was found.

        Crucially, once an explicit marker is found but its payload
        cannot be parsed, this method returns (True, None). It NEVER
        falls back to arbitrary intermediate numbers elsewhere in the
        reasoning trace.
        """

        matches = []

        for pattern in self.EXPLICIT_FINAL_PATTERNS:
            matches.extend(
                pattern.finditer(response)
            )

        if not matches:
            return False, None

        # Use the final explicit-answer marker in the response.
        match = max(
            matches,
            key=lambda item: item.start(),
        )

        answer = (
            match.group("answer")
            .strip()
        )

        if self.dataset in MULTIPLE_CHOICE_DATASETS:
            return (
                True,
                self._extract_letter(
                    answer
                ),
            )

        if self.dataset in YES_NO_DATASETS:
            match_yes_no = (
                self.YES_NO_PATTERN.search(
                    answer
                )
            )

            if match_yes_no:
                return (
                    True,
                    match_yes_no.group(1).lower(),
                )

            return True, None

        if self.dataset in TRUE_FALSE_UNKNOWN_DATASETS:
            match_tfu = (
                self.TRUE_FALSE_UNKNOWN_PATTERN.search(
                    answer
                )
            )

            if match_tfu:
                return (
                    True,
                    match_tfu.group(1).capitalize(),
                )

            return True, None

        # Numeric dataset.
        number = self._extract_numeric_answer(
            answer
        )

        if number is not None:
            return True, number

        # Explicit marker + malformed/unsupported payload must not
        # trigger arbitrary fallback extraction.
        return True, None

    # ------------------------------------------------------------------
    # Boxed answer extraction
    # ------------------------------------------------------------------

    def _extract_boxed_answer(
        self,
        response: str,
    ) -> tuple[bool, str | None]:
        """
        Extract a boxed final answer.

        Handles:

            \\boxed{42}
            $\\boxed{42}$
            boxed{430}
            \\boxed{$12}
            \\boxed{c = -80}

        Returns
        -------
        tuple[bool, str | None]
            (True, parsed_answer) when a boxed expression was found.
            (False, None) when no boxed expression was found.
        """

        marker_positions = []

        for marker in (
            r"\boxed",
            "boxed",
        ):
            start = 0

            while True:
                position = response.find(
                    marker,
                    start,
                )

                if position == -1:
                    break

                # Avoid matching "unboxed", "boxedness", etc.
                before_ok = (
                    position == 0
                    or not response[
                        position - 1
                    ].isalnum()
                )

                after_position = (
                    position
                    + len(marker)
                )

                after_ok = (
                    after_position >= len(response)
                    or not response[
                        after_position
                    ].isalnum()
                )

                if before_ok and after_ok:
                    marker_positions.append(
                        position
                    )

                start = after_position

        if not marker_positions:
            return False, None

        marker_position = max(
            marker_positions
        )

        if response.startswith(
            r"\boxed",
            marker_position,
        ):
            marker_length = len(
                r"\boxed"
            )
        else:
            marker_length = len(
                "boxed"
            )

        marker_end = (
            marker_position
            + marker_length
        )

        remainder = response[
            marker_end:
        ].lstrip()

        if not remainder.startswith("{"):
            return True, None

        # Parse matching braces safely, including nested braces.
        depth = 0
        closing_index = None

        for index, char in enumerate(
            remainder
        ):

            if char == "{":
                depth += 1

            elif char == "}":
                depth -= 1

                if depth == 0:
                    closing_index = index
                    break

        if closing_index is None:
            return True, None

        content = remainder[
            1:closing_index
        ].strip()

        content = (
            content
            .strip()
            .strip("$")
            .strip()
        )

        if not content:
            return True, None

        if self.dataset in MULTIPLE_CHOICE_DATASETS:
            return (
                True,
                self._extract_letter(
                    content
                ),
            )

        if self.dataset in YES_NO_DATASETS:
            match = (
                self.YES_NO_PATTERN.search(
                    content
                )
            )

            if match:
                return (
                    True,
                    match.group(1).lower(),
                )

            return True, None

        if self.dataset in TRUE_FALSE_UNKNOWN_DATASETS:
            match = (
                self.TRUE_FALSE_UNKNOWN_PATTERN.search(
                    content
                )
            )

            if match:
                return (
                    True,
                    match.group(1).capitalize(),
                )

            return True, None

        # Numeric dataset.
        return (
            True,
            self._extract_numeric_answer(
                content
            ),
        )

    # ------------------------------------------------------------------
    # Main parser
    # ------------------------------------------------------------------

    def parse(
        self,
        response: str,
    ) -> str | None:

        response = response.strip()

        if not response:
            return None

        # ----------------------------------------------------------
        # 1. Explicit boxed answer
        # ----------------------------------------------------------

        boxed_found, boxed_answer = (
            self._extract_boxed_answer(
                response
            )
        )

        if boxed_found:
            return boxed_answer

        # ----------------------------------------------------------
        # 2. Explicit textual final-answer markers
        # ----------------------------------------------------------

        explicit_found, explicit_answer = (
            self._extract_explicit_final_answer(
                response
            )
        )

        if explicit_found:
            return explicit_answer

        # ----------------------------------------------------------
        # 3. Dataset-specific fallbacks
        # ----------------------------------------------------------

        if self.dataset in MULTIPLE_CHOICE_DATASETS:
            return self._parse_multiple_choice(
                response
            )

        if self.dataset in YES_NO_DATASETS:
            return self._parse_yes_no(
                response
            )

        if self.dataset in TRUE_FALSE_UNKNOWN_DATASETS:
            return self._parse_true_false_unknown(
                response
            )

        return self._parse_numeric(response)

    # ------------------------------------------------------------------
    # Numeric parsing
    # ------------------------------------------------------------------

    def _extract_number(
        self,
        text: str,
    ) -> str | None:

        boxed = re.search(
            r"\\boxed\s*\{\s*"
            r"(?P<answer>-?(?:\d{1,3}(?:,\d{3})+|\d+)"
            r"(?:\.\d+)?)"
            r"\s*\}",
            text,
            flags=re.IGNORECASE,
        )

        if boxed:
            return (
                boxed.group("answer")
                .replace(",", "")
            )

        match = self.NUMBER_PATTERN.search(
            text
        )

        if not match:
            return None

        return (
            match.group(0)
            .replace(",", "")
        )

    def _parse_numeric(
        self,
        response: str,
    ) -> str | None:
        """
        Parse numeric answers conservatively.

        Extraction order:

        1. boxed expression
        2. final-answer line
        3. bare numeric response
        4. final natural-language line

        Arbitrary intermediate numbers elsewhere in reasoning are
        never scanned.
        """

        # ----------------------------------------------------------
        # 1. LaTeX boxed answer
        # ----------------------------------------------------------

        boxed_matches = re.findall(
            r"\\boxed\s*\{\s*([^{}]+?)\s*\}",
            response,
            flags=re.IGNORECASE,
        )

        if boxed_matches:
            answer = (
                boxed_matches[-1]
                .strip()
            )

            number = self._extract_numeric_answer(
                answer
            )

            if number is not None:
                return number

            return None

        # ----------------------------------------------------------
        # 2. Explicit answer line
        # ----------------------------------------------------------

        final_line_patterns = (
            re.compile(
                r"^\s*"
                r"(?:therefore,?\s+)?"
                r"(?:the\s+)?"
                r"(?:answer|result)"
                r"\s*(?:is|=|:)\s*"
                r"(?P<answer>.+?)"
                r"\s*$",
                flags=re.IGNORECASE | re.MULTILINE,
            ),
            re.compile(
                r"^\s*"
                r"final\s+answer"
                r"\s*(?::|=)\s*"
                r"(?P<answer>.+?)"
                r"\s*$",
                flags=re.IGNORECASE | re.MULTILINE,
            ),
            re.compile(
                r"^\s*"
                r"the\s+final\s+answer\s+is"
                r"\s*:?\s*"
                r"(?P<answer>.+?)"
                r"\s*$",
                flags=re.IGNORECASE | re.MULTILINE,
            ),
        )

        matches = []

        for pattern in final_line_patterns:
            matches.extend(
                pattern.finditer(response)
            )

        if matches:
            match = max(
                matches,
                key=lambda item: item.start(),
            )

            number = self._extract_numeric_answer(
                match.group("answer")
            )

            return number

        # ----------------------------------------------------------
        # 3. Entire response is a bare numeric answer
        # ----------------------------------------------------------

        bare = response.strip()

        bare_normalized = (
            bare
            .replace(",", "")
            .replace("$", "")
            .replace("€", "")
            .replace("£", "")
            .strip()
        )

        if re.fullmatch(
            r"-?\d+(?:\.\d+)?",
            bare_normalized,
        ):
            return bare_normalized

        # ----------------------------------------------------------
        # 4. Last-line natural-language terminal answer
        # ----------------------------------------------------------

        non_empty_lines = [
            line.strip()
            for line in response.splitlines()
            if line.strip()
        ]

        if not non_empty_lines:
            return None

        last_line = non_empty_lines[-1]

        terminal = (
            self._extract_terminal_numeric_line(
                last_line
            )
        )

        if terminal is not None:
            return terminal

        # ----------------------------------------------------------
        # 5. No reliable numeric answer
        # ----------------------------------------------------------

        return None

    # ------------------------------------------------------------------
    # Multiple choice
    # ------------------------------------------------------------------

    def _parse_multiple_choice(
        self,
        response: str,
    ) -> str | None:

        bare = response.strip().strip(
            "().: \t\n"
        )

        if (
            len(bare) == 1
            and bare.upper() in self.valid_letters
        ):
            return bare.upper()

        return None

    def _extract_letter(
        self,
        text: str,
    ) -> str | None:
        """
        Extract a valid multiple-choice letter.

        Handles:

            B
            B.
            (B)
            [B]
            B. remorse
            $\\boxed{B}$
            The answer is B
        """

        text = text.strip()

        normalized = text.replace(
            r"\boxed",
            "",
        )

        normalized = normalized.replace(
            "$",
            "",
        ).strip()

        leading_match = re.match(
            r"^[\s(\[\{]*([A-Z])(?=[\s.)\]}:,]|$)",
            normalized,
            flags=re.IGNORECASE,
        )

        if leading_match:
            letter = (
                leading_match
                .group(1)
                .upper()
            )

            if letter in self.valid_letters:
                return letter

            return None

        match = self._letter_pattern.search(
            normalized.upper()
        )

        if match:
            return match.group(1)

        return None

    # ------------------------------------------------------------------
    # Yes/No
    # ------------------------------------------------------------------

    def _parse_yes_no(
        self,
        response: str,
    ) -> str | None:

        matches = self.YES_NO_PATTERN.findall(
            response
        )

        if matches:
            return matches[-1].lower()

        return None

    # ------------------------------------------------------------------
    # True / False / Unknown
    # ------------------------------------------------------------------

    def _parse_true_false_unknown(
        self,
        response: str,
    ) -> str | None:

        matches = (
            self.TRUE_FALSE_UNKNOWN_PATTERN.findall(
                response
            )
        )

        if matches:
            return matches[-1].capitalize()

        return None