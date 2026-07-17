"""
Thought Template representation.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True, frozen=True)
class ThoughtTemplate:
    """
    One entry from the BoT Meta Buffer.
    """

    description: str
    category: str
    template: str