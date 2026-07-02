"""
Container for model outputs.
"""
from __future__ import annotations

from dataclasses import dataclass, field

@dataclass(slots=True)
class GenerationResult:
    """
    Output produced by a language model
    """

    prompt: str

    response: str

    parsed_answer: str | None = None

    reasoning_trace: str | None = None

    finish_reason: str | None = None

    latency: float | None = None

    input_tokens: int | None = None

    output_tokens: int | None = None

    metadata: dict = field(default_factory=dict)

