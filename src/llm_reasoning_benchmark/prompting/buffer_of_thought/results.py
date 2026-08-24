"""
Intermediate BoT pipeline results.
"""

from __future__ import annotations

from dataclasses import dataclass

from .thought_template import ThoughtTemplate


@dataclass(slots=True)
class DistillationResult:
    """
    Output of the problem distillation stage.
    """

    text: str

    input_tokens: int | None = None
    output_tokens: int | None = None
    latency: float | None = None


@dataclass(slots=True)
class RetrievalResult:
    """
    Output of semantic template retrieval.

    retrieval_latency records the time spent generating the query
    embedding and performing semantic template retrieval.
    """

    template: ThoughtTemplate | None

    similarity: float | None

    retrieval_latency: float = 0.0

@dataclass(slots=True)
class InstantiationResult:
    """
    Output of template instantiation.

    Cost fields stay at their default (None) when this stage doesn't
    run at all (no template retrieved) -- see workflow.py, which
    treats that specific case as a genuine zero contribution to total
    cost, not as "accounting incomplete".
    """

    text: str

    input_tokens: int | None = None
    output_tokens: int | None = None
    latency: float | None = None
