"""
Default answer parser.
"""

from __future__ import annotations

import re

from .base import AnswerParser


class DefaultAnswerParser(AnswerParser):
    """
    Generic parser for reasoning benchmarks.
    """

    FINAL_PATTERNS = (
        r"Final\s*Answer\s*:\s*(.+)",
        r"Answer\s*:\s*(.+)",
        r"####\s*(.+)",
        r"The answer is\s*(.+)",
        r"The final answer is\s*(.+)",
    )

    NUMBER_PATTERN = re.compile(
        r"-?\d+(?:\.\d+)?"
    )

    def parse(
        self,
        response: str,
    ) -> str | None:

        response = response.strip()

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

                number = self.NUMBER_PATTERN.search(
                    answer,
                )

                if number:

                    return number.group(0)

                return answer

        #
        # If the whole response is just a number,
        # return it.
        #

        if self.NUMBER_PATTERN.fullmatch(response):

            return response

        #
        # Otherwise return the LAST number appearing
        # in the response.
        #

        numbers = self.NUMBER_PATTERN.findall(
            response,
        )

        if numbers:

            return numbers[-1]

        return None