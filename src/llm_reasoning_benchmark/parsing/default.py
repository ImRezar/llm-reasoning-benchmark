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
        r"Final Answer:\s*(.+)",
        r"Answer:\s*(.+)",
        r"####\s*(.+)",
    )

    def parse(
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
                return match.group(1).strip()

        return None