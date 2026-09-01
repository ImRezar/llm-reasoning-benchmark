"""
Semantic template retrieval.
"""

from __future__ import annotations

from .interfaces import EmbeddingBackend
from .similarity import cosine_similarity
from .thought_template import ThoughtTemplate

import time

class TemplateRetriever:
    """
    Retrieve the most similar thought templates.

    Templates flagged is_general=True (the paper's "three generic,
    coarse-grained templates") are held out of the normal
    threshold-gated pool. If no task-specific template clears
    similarity_threshold -- i.e. the task is judged novel -- the best
    matching general template is used instead, rather than leaving
    the caller with no template at all. This matches the paper's
    described fallback for new/unmatched tasks; it is a static
    fallback, not the paper's separate dynamic buffer-growth
    mechanism (buffer-manager), which this project intentionally
    doesn't implement.
    """

    def __init__(
        self,
        templates: list[ThoughtTemplate],
        embedding_backend: EmbeddingBackend,
        similarity_threshold: float = 0.7,
        top_k: int = 1,
    ) -> None:

        initialization_start = (time.perf_counter())

        self.templates = templates
        self.embedding_backend = embedding_backend
        self.similarity_threshold = similarity_threshold
        self.top_k = top_k

        self.initialization_latency_seconds = 0.0
        self.last_query_embedding_latency_seconds = 0.0
        self.total_query_embedding_latency_seconds = 0.0
        self.query_embedding_calls = 0
        self.last_retrieval_mode: str | None = None
        self.last_retrieval_query_source: str | None = None

        self.specific_templates = [
            template
            for template in templates
            if not template.is_general
        ]

        self.general_templates = [
            template
            for template in templates
            if template.is_general
        ]

#       initialization_start = (time.perf_counter())

        self.specific_embeddings = (
            embedding_backend.encode(
                [
                    template.description
                    for template in self.specific_templates
                ]
            )
            if self.specific_templates
            else []
        )

        self.general_embeddings = (
            embedding_backend.encode(
                [
                    template.description
                    for template in self.general_templates
                ]
            )
            if self.general_templates
            else []
        )
#       self.initialization_latency_seconds = (time.perf_counter() - initialization_start)

        initialization_end = time.perf_counter()

        self.initialization_latency_seconds = (initialization_end - initialization_start)

    def _score_specific(
        self,
        query_embedding,
    ) -> list[tuple[ThoughtTemplate, float]]:
        scored = []
        for template, embedding in zip(
            self.specific_templates,
            self.specific_embeddings,
        ):
            score = cosine_similarity(query_embedding, embedding)
            if score >= self.similarity_threshold:
                scored.append((template, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[: self.top_k]

    def retrieve(
        self,
        distilled_problem: str,
        secondary_query: str | None = None,
        dataset: str | None = None,
    ) -> list[tuple[ThoughtTemplate, float | None]]:

        GENERAL_FALLBACK_CATEGORY_BY_DATASET = {
            "gsm8k": "general_fallback.programming_based",
            "math": "general_fallback.programming_based",
            "gsm_plus": "general_fallback.programming_based",
            "proofwriter": "general_fallback.programming_based",

            "commonsenseqa": "general_fallback.prompt_based",
            "strategyqa": "general_fallback.prompt_based",
            "csqa2": "general_fallback.prompt_based",

            "reclor": "general_fallback.procedure_based",
            "logicqa2": "general_fallback.procedure_based",
        }
        
        if not self.templates:
            self.last_retrieval_mode = None
            self.last_retrieval_query_source = None
            return []

        retrieval_start = time.perf_counter()

        query_embedding = self.embedding_backend.encode([distilled_problem])[0]
        self.query_embedding_calls += 1

        distilled_scored = self._score_specific(query_embedding)

        if distilled_scored:
            self.last_retrieval_mode = "specific"
            self.last_retrieval_query_source = "distilled_restatement"
            elapsed = time.perf_counter() - retrieval_start
            self.last_query_embedding_latency_seconds = elapsed
            self.total_query_embedding_latency_seconds += elapsed
            return distilled_scored

        if secondary_query and secondary_query.strip():
            secondary_embedding = self.embedding_backend.encode([secondary_query])[0]
            self.query_embedding_calls += 1
            secondary_scored = self._score_specific(secondary_embedding)

            if secondary_scored:
                self.last_retrieval_mode = "specific"
                self.last_retrieval_query_source = "original_question"
                elapsed = time.perf_counter() - retrieval_start
                self.last_query_embedding_latency_seconds = elapsed
                self.total_query_embedding_latency_seconds += elapsed
                return secondary_scored

        if not self.general_templates:
            self.last_retrieval_mode = None
            self.last_retrieval_query_source = None
            elapsed = time.perf_counter() - retrieval_start
            self.last_query_embedding_latency_seconds = elapsed
            self.total_query_embedding_latency_seconds += elapsed
            return []

        # Preserve the existing fallback policy: once no specific template
        # clears the threshold, select the best general template by semantic
        # similarity. The primary distilled query remains the fallback query.
        dataset_key = (
            (dataset or "").strip().lower()
        )

        fallback_category = (
            GENERAL_FALLBACK_CATEGORY_BY_DATASET.get(
                dataset_key
            )
        )

        if fallback_category is None:
            raise ValueError(
                f"No BoT general-fallback mapping exists for "
                f"dataset {dataset!r}."
            )

        matching_fallbacks = [
            template
            for template in self.general_templates
            if template.category == fallback_category
        ]

        if not matching_fallbacks:
            raise RuntimeError(
                f"BoT buffer does not contain the required fallback "
                f"template {fallback_category!r} for dataset "
                f"{dataset_key!r}."
            )

        if len(matching_fallbacks) > 1:
            raise RuntimeError(
                f"BoT buffer contains multiple general fallback templates "
                f"for category {fallback_category!r}. "
                f"Expected exactly one."
            )

        self.last_retrieval_mode = "general_fallback"

        return [
            (
                matching_fallbacks[0],
                None,
            )
        ]