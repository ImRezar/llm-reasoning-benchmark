"""
Meta Buffer loader.
"""

from __future__ import annotations

import json
from pathlib import Path

from .thought_template import ThoughtTemplate


class BufferLoader:
    """
    Load the Meta Buffer from disk.
    """

    def __init__(self, buffer_path: str | Path):

        self.buffer_path = Path(buffer_path)

    def load(self) -> list[ThoughtTemplate]:

        if not self.buffer_path.exists():
            raise FileNotFoundError(self.buffer_path)

        with self.buffer_path.open(
            "r",
            encoding="utf-8",
        ) as file:

            data = json.load(file)

        templates = []

        for item in data:

            templates.append(

                ThoughtTemplate(
                    description=item["description"],
                    category=item["category"],
                    template=item["template"],
                    is_general=item.get(
                        "is_general",
                        False,
                    ),
                )

            )

        return templates
