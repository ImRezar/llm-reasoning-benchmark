"""
Embedding backends used by Buffer-of-Thought.
"""

from ..interfaces import EmbeddingBackend
from .dummy import DummyEmbeddingBackend
from .sentence_transformer import SentenceTransformerEmbeddingBackend

__all__ = [
    "EmbeddingBackend",
    "DummyEmbeddingBackend",
    "SentenceTransformerEmbeddingBackend",
]
