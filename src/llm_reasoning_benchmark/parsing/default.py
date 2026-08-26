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

    # NOTE: these patterns intentionally do NOT anchor the trigger
    # phrase to the start of a line (no `^`). An earlier version did,
    # and it silently failed on the majority of real model output,
    # where the trigger phrase sits mid-sentence -- e.g. "Therefore,
    # the correct answer is B." never matched "^...The correct answer
    # is", since "Therefore, " precedes it on the same line. `$` (with
    # MULTILINE) still bounds the capture to the rest of that line, so
    # this doesn't risk bleeding into unrelated later lines.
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
    )

    # Matches comma-grouped integers/decimals (e.g. "1,234.5"), unlike
    # the previous \d+(?:\.\d+)? pattern which stopped at the first
    # comma and would have silently truncated any answer >= 1000.
    NUMBER_PATTERN = re.compile(
        r"-?[\d,]*\d(?:\.\d+)?"
    )

    # Matches step-heading numbers ("Step 10:", "## Step 15:") so they
    # can be excluded from the numeric fallback scan below. Without
    # this, "## Step 15:" with no stated final answer (e.g. a
    # truncated generation) gets mistaken for the answer, since 15 is
    # otherwise the last number in the text.
    STEP_HEADING_PATTERN = re.compile(
        r"^\s*#{0,6}\s*step\s+\d+\s*:?",
        flags=re.IGNORECASE | re.MULTILINE,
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

        The distinction between "marker not found" and
        "marker found but invalid" is important. Once a model
        explicitly states a final answer, we must not fall back to
        arbitrary letters/numbers elsewhere in the reasoning trace,
        because those may belong to the reasoning itself.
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

        answer = match.group("answer").strip()

        if self.dataset in MULTIPLE_CHOICE_DATASETS:
            return True, self._extract_letter(answer)

        if self.dataset in YES_NO_DATASETS:
            match_yes_no = self.YES_NO_PATTERN.search(
                answer
            )

            if match_yes_no:
                return True, match_yes_no.group(1).lower()

            return True, None

        if self.dataset in TRUE_FALSE_UNKNOWN_DATASETS:
            match_tfu = self.TRUE_FALSE_UNKNOWN_PATTERN.search(
                answer
            )

            if match_tfu:
                return True, match_tfu.group(1).capitalize()

            return True, None

        # Numeric datasets.
        number = self._extract_number(answer)

        if number is not None:
            return True, number

        return True, answer

    def _extract_boxed_answer(
        self,
        response: str,
    ) -> tuple[bool, str | None]:
        """
        Extract a boxed final answer.

        Handles both LaTeX and plain-text variants:

            \\boxed{42}
            $\\boxed{42}$
            boxed{42}
            boxed{$12}
            \\boxed{$12}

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

                marker_positions.append(
                    position
                )

                start = (
                    position
                    + len(marker)
                )

        if not marker_positions:
            return False, None

        # Use the last boxed expression in the response.
        marker_position = max(
            marker_positions
        )

        marker_end = (
            marker_position
            + (
                len(r"\boxed")
                if response.startswith(
                    r"\boxed",
                    marker_position,
                )
                else len("boxed")
            )
        )

        remainder = response[
            marker_end:
        ].lstrip()

        if not remainder.startswith("{"):
            return True, None

        # Parse the matching closing brace instead of using
        # a greedy regex. This safely handles nested braces.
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

        # Strip common math-mode wrappers and whitespace.
        content = content.strip()
        content = content.strip("$").strip()

        if not content:
            return True, None

        # Dataset-aware extraction.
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

    def _extract_numeric_answer(
        self,
        text: str,
    ) -> str | None:
        """
        Extract a numeric answer from an answer expression.

        This method is intentionally conservative. It accepts:
            42
            -42
            42.5
            1,234
            1,234.5
            $12
            $1,234.50

        It does NOT evaluate symbolic expressions.
        """

        normalized = (
            text
            .strip()
            .replace(",", "")
        )

        # Remove common currency notation.
        normalized = (
            normalized
            .replace("$", "")
            .strip()
        )

        # Accept a pure numeric answer.
        if re.fullmatch(
            r"-?\d+(?:\.\d+)?",
            normalized,
        ):
            return normalized

        return None

    def parse(
        self,
        response: str,
    ) -> str | None:

        response = response.strip()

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

    def _extract_number(
        self,
        text: str,
    ) -> str | None:

        # Prefer an explicitly boxed numeric answer, e.g.
        # \boxed{40}, $\boxed{40}, or boxed{40}.
        boxed = re.search(
            r"\\boxed\s*\{\s*(?P<answer>-?[\d,]+(?:\.\d+)?)\s*\}",
            text,
            flags=re.IGNORECASE,
        )

        if boxed:
            return boxed.group("answer").replace(",", "")

        match = self.NUMBER_PATTERN.search(text)

        if not match:
            return None

        return match.group(0).replace(",", "")

    def _parse_numeric(
        self,
        response: str,
    ) -> str | None:
        """
        Parse numeric answers without scanning arbitrary reasoning text.

        Accepted forms include:

            40
            40.0
            -13
            1,234.5
            \\boxed{13}
            \\boxed{-13.5}

        A bare numeric response is accepted.

        An arbitrary number appearing inside reasoning is NOT accepted,
        because that number may be an intermediate calculation rather
        than the final answer.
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
            answer = boxed_matches[-1].strip()

            number = self._extract_number(
                answer
            )

            if number is not None:
                return number

            return None

        # ----------------------------------------------------------
        # 2. Common final-answer sentence on its own line
        # ----------------------------------------------------------

        final_line_patterns = (
            re.compile(
                r"^\s*"
                r"(?:therefore,?\s+)?"
                r"(?:the\s+)?"
                r"(?:answer|result)"
                r"\s*(?:is|=|:)\s*"
                r"(?P<answer>-?[\d,]+(?:\.\d+)?)"
                r"\s*[.!]?\s*$",
                flags=re.IGNORECASE | re.MULTILINE,
            ),
            re.compile(
                r"^\s*"
                r"final\s+answer"
                r"\s*(?::|=)\s*"
                r"(?P<answer>-?[\d,]+(?:\.\d+)?)"
                r"\s*[.!]?\s*$",
                flags=re.IGNORECASE | re.MULTILINE,
            ),
            re.compile(
                r"^\s*"
                r"the\s+final\s+answer\s+is"
                r"\s*:?\s*"
                r"(?P<answer>-?[\d,]+(?:\.\d+)?)"
                r"\s*[.!]?\s*$",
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

            return (
                match.group("answer")
                .replace(",", "")
            )

        # ----------------------------------------------------------
        # 3. Entire response is a number
        # ----------------------------------------------------------

        bare = response.strip()

        bare_normalized = bare.replace(
            ",",
            "",
        )

        if re.fullmatch(
            r"-?\d+(?:\.\d+)?",
            bare_normalized,
        ):
            return bare_normalized

        # ----------------------------------------------------------
        # 4. No reliable numeric answer
        # ----------------------------------------------------------

        return None

    # ------------------------------------------------------------------
    # Multiple choice (ReClor, LogiQA2, CommonsenseQA)
    # ------------------------------------------------------------------

    def _parse_multiple_choice(
        self,
        response: str,
    ) -> str | None:

        #
        # No explicit final-answer marker was found.
        #
        # Only accept a response that is itself a valid choice letter.
        # Do NOT scan arbitrary reasoning text because letters occurring
        # in the reasoning/options can be mistaken for the answer.
        #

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
        Extract a valid multiple-choice letter from an answer expression.

        Handles forms such as:
            B
            B.
            (B)
            [B]
            B. remorse
            $\boxed{B}$
            \\boxed{B}
            The answer is B
        """

        text = text.strip()

        # Normalize common LaTeX wrappers.
        normalized = text.replace(
            r"\boxed",
            "",
        )

        normalized = normalized.replace(
            "$",
            "",
        ).strip()

        # Look first at the beginning of the answer expression.
        #
        # This is important for:
        #     B. remorse
        #     B) remorse
        #     (B) remorse
        #     [B] remorse
        #
        leading_match = re.match(
            r"^[\s(\[\{]*([A-Z])(?=[\s.)\]}:,]|$)",
            normalized,
            flags=re.IGNORECASE,
        )

        if leading_match:
            letter = leading_match.group(1).upper()

            if letter in self.valid_letters:
                return letter

            # An explicit answer began with an invalid letter.
            return None

        # Handle a response that contains a valid standalone letter.
        match = self._letter_pattern.search(
            normalized.upper()
        )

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

        matches = self.YES_NO_PATTERN.findall(
            response
        )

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

        matches = (
            self.TRUE_FALSE_UNKNOWN_PATTERN.findall(
                response
            )
        )

        if matches:
            return matches[-1].capitalize()

        return None
