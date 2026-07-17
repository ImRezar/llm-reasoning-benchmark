"""
Semantic template retrieval.
"""

from __future__ import annotations

from .interfaces import EmbeddingBackend
from .similarity import cosine_similarity
from .thought_template import ThoughtTemplate


class TemplateRetriever:
    """
    Retrieve the most similar thought templates.
    """

    def __init__(
        self,
        templates: list[ThoughtTemplate],
        embedding_backend: EmbeddingBackend,
        similarity_threshold: float = 0.6,
        top_k: int = 1,
    ) -> None:

        self.templates = templates
        self.embedding_backend = embedding_backend
        self.similarity_threshold = similarity_threshold
        self.top_k = top_k

        descriptions = [
            template.description
            for template in templates
        ]

        self.template_embeddings = (
            embedding_backend.encode(
                descriptions
            )
        )

    def retrieve(
        self,
        distilled_problem: str,
    ) -> list[tuple[ThoughtTemplate, float]]:

        if not self.templates:
            return []

        query_embedding = (
            self.embedding_backend.encode(
                [distilled_problem]
            )[0]
        )

        scored = []

        for template, embedding in zip(
            self.templates,
            self.template_embeddings,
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

        return scored[: self.top_k]