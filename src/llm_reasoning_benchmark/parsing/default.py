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

    def parse(
        self,
        response: str,
    ) -> str | None:

        response = response.strip()

        explicit_found, explicit_answer = (
            self._extract_explicit_final_answer(
                response
            )
        )

        if explicit_found:
            return explicit_answer

        if self.dataset in MULTIPLE_CHOICE_DATASETS:
            return self._parse_multiple_choice(response)

        if self.dataset in YES_NO_DATASETS:
            return self._parse_yes_no(response)

        if self.dataset in TRUE_FALSE_UNKNOWN_DATASETS:
            return self._parse_true_false_unknown(response)

        return self._parse_numeric(response)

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
        # If the whole response is just a number, return it.
        #

        stripped_for_fullmatch = response.replace(",", "")

        if re.fullmatch(
            r"-?\d+(?:\.\d+)?",
            stripped_for_fullmatch,
        ):
            return stripped_for_fullmatch

        #
        # No explicit final-answer marker was found.
        #
        # As a fallback, return the LAST number appearing in the
        # generated response -- but first mask out step-heading
        # numbers ("Step 10:", "## Step 15:"), which are not answers
        # and would otherwise be mistaken for one whenever the
        # response has no real stated conclusion (e.g. it was cut off
        # by max_new_tokens before finishing). This does NOT recover
        # answers from genuinely truncated generations -- if the real
        # answer was never generated, no text-level fix can produce
        # it; see GenerationResult.metadata["truncated"] for a
        # reliable, generation-time signal of that case instead of
        # trying to guess it from the text here.
        #

        masked_response = self.STEP_HEADING_PATTERN.sub(
            "",
            response,
        )

        numbers = self.NUMBER_PATTERN.findall(masked_response)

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
