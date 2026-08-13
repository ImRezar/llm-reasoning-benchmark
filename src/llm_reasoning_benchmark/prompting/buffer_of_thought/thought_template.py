"""
Thought Template representation.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True, frozen=True)
class ThoughtTemplate:
    """
    One entry from the BoT Meta Buffer.

    is_general marks one of the paper's "three generic, coarse-grained
    templates" used as a fallback when no task-specific template
    clears the similarity threshold (i.e. the task is judged novel).
    These are ordinary buffer entries, just flagged so the retriever
    can treat them as a guaranteed last resort rather than requiring
    them to individually clear the same threshold as task-specific
    templates. Defaults to False so existing buffer.json entries
    without this field still load correctly.
    """

    description: str
    category: str
    template: str
    is_general: bool = False
