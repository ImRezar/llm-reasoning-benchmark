from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class Question:
    """"Canonical representation of one reasoning example.

        Every dataset in the benchmark is converted into this format.
    """
    id: str

    dataset: str

    split: str

    task: str

    question: str

    answer: any

    metadata: dict[str, object] = field(default_factory=dict)