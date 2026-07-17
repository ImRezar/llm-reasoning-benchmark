"""
Dummy embedding backend.

Used only until the real embedding model
is introduced in Phase 2.
"""

from __future__ import annotations

from ..interfaces import EmbeddingBackend


class DummyEmbeddingBackend(
    EmbeddingBackend,
):

    def encode(
        self,
        texts: list[str],
    ) -> list:

        return []