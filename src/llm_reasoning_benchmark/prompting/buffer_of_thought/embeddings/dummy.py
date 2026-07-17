"""
Dummy embedding backend.

Temporary implementation used during
Phase 1.
"""

from __future__ import annotations

import hashlib

from ..interfaces import EmbeddingBackend


class DummyEmbeddingBackend(
    EmbeddingBackend,
):

    VECTOR_DIMENSION = 16

    def encode(
        self,
        texts: list[str],
    ) -> list[list[float]]:

        vectors = []

        for text in texts:

            digest = hashlib.sha256(
                text.encode("utf-8")
            ).digest()

            vector = [
                byte / 255.0
                for byte in digest[
                    : self.VECTOR_DIMENSION
                ]
            ]

            vectors.append(vector)

        return vectors