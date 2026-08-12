"""
Sentence-Transformers embedding backend.

Phase-2 implementation used by Buffer-of-Thought.
"""

from __future__ import annotations

import transformers


from sentence_transformers import SentenceTransformer

from ..interfaces import EmbeddingBackend


class SentenceTransformerEmbeddingBackend(
    EmbeddingBackend,
):
    """
    Sentence-Transformers implementation of EmbeddingBackend.

    The backend converts text into dense semantic embeddings and
    returns ordinary Python lists so that the existing
    TemplateRetriever and cosine_similarity implementation can remain
    unchanged.
    """

    DEFAULT_MODEL_NAME = (
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name

        self.device = device

        if device is None:
            self.model = SentenceTransformer(
                model_name,
            )
        else:
            self.model = SentenceTransformer(
                model_name,
                device=device,
            )

    def encode(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """
        Encode a list of texts into dense embedding vectors.

        Returns
        -------
        list[list[float]]
            One embedding vector per input text.
        """

        if not texts:
            return []

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        return embeddings.tolist()

    @property
    def embedding_dimension(self) -> int:
        """
        Dimensionality of the produced embeddings.
        """

        return int(
            self.model.get_sentence_embedding_dimension()
        )

    @property
    def metadata(self) -> dict[str, object]:
        """
        Metadata describing the embedding backend.
        """

        return {
            "backend": self.__class__.__name__,
            "model_name": self.model_name,
            "embedding_dimension": self.embedding_dimension,
            "device": str(
                self.model.device
            ),
        }