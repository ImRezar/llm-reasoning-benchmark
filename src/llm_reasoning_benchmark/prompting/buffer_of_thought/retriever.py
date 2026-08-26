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

        initialization_end = (time.perf_counter())

        self.initialization_latency_seconds = (initialization_end - initialization_start)

    def retrieve(
        self,
        distilled_problem: str,
        secondary_query: str | None = None,
    ) -> list[tuple[ThoughtTemplate, float]]:

        if not self.templates:
            return []

        query_start = (
            time.perf_counter()
        )

        query_embedding = (
            self.embedding_backend.encode(
                [distilled_problem]
            )[0]
        )

        query_latency = (
            time.perf_counter()
            - query_start
        )

        self.last_query_embedding_latency_seconds = (
            query_latency
        )

        self.total_query_embedding_latency_seconds += (
            query_latency
        )

        self.query_embedding_calls += 1

        scored = []

        for template, embedding in zip(
            self.specific_templates,
            self.specific_embeddings,
        ):

            score = cosine_similarity(
                query_embedding,
                embedding,
            )

            if score >= self.similarity_threshold:

                scored.append(
                    (
                        template,
                        score,
                    )
                )

        scored.sort(
            key=lambda item: item[1],
            reverse=True,
        )

        if scored:

            self.last_retrieval_mode = ("specific")
            
            return scored[: self.top_k]

        # If the distilled representation is too abstract to match a
# task-specific template, make one additional pass using the
# original problem text. This preserves the existing threshold
# and general-template fallback policy while reducing false
# "novel task" decisions caused by weak distillation.
        if secondary_query:

            secondary_embedding = (
                self.embedding_backend.encode(
                    [secondary_query]
                )[0]
            )

            secondary_scored = []

            for template, embedding in zip(
                self.specific_templates,
                self.specific_embeddings,
            ):

                score = cosine_similarity(
                    secondary_embedding,
                    embedding,
                )

                if score >= self.similarity_threshold:
                    secondary_scored.append(
                        (
                            template,
                            score,
                        )
                    )

            secondary_scored.sort(
                key=lambda item: item[1],
                reverse=True,
            )

            if secondary_scored:
                return secondary_scored[: self.top_k]

        # Fallback: no task-specific template cleared the threshold,
        # i.e. this is judged a novel task. The paper always assigns
        # one of the general templates in this case rather than
        # proceeding with no template guidance -- so this branch is
        # NOT threshold-gated; it always returns the best-matching
        # general template if any exist.
        if not self.general_templates:
            return []

        general_scored = [
            (
                template,
                cosine_similarity(query_embedding, embedding),
            )
            for template, embedding in zip(
                self.general_templates,
                self.general_embeddings,
            )
        ]

        general_scored.sort(
            key=lambda item: item[1],
            reverse=True,
        )

        self.last_retrieval_mode = ("general_fallback")

        return general_scored[: self.top_k]
