"""
Model factory.
"""

from __future__ import annotations

from .interface import BaseModel
from .registry import ModelRegistry


class ModelFactory:
    """
    Factory for constructing model backends.
    """

    @staticmethod
    def create(
        *,
        backend: str,
        model_name: str,
    ) -> BaseModel:
        """
        Construct a model backend.
        """

        backend_class = ModelRegistry.get(
            backend,
        )

        return backend_class(
            model_name=model_name,
        )