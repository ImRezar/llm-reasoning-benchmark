"""
Model backend registry.
"""

from __future__ import annotations

from typing import Type

from .interface import BaseModel


class ModelRegistry:
    """
    Registry of available model backends.
    """

    _BACKENDS: dict[str, Type[BaseModel]] = {}

    @classmethod
    def register(
        cls,
        name: str,
        backend: Type[BaseModel],
    ) -> None:
        """
        Register a backend.
        """

        key = name.lower()

        if key in cls._BACKENDS:
            raise ValueError(
                f"Backend '{key}' is already registered."
            )

        cls._BACKENDS[key] = backend

    @classmethod
    def get(
        cls,
        name: str,
    ) -> Type[BaseModel]:
        """
        Retrieve a backend.
        """

        key = name.lower()

        if key not in cls._BACKENDS:
            raise ValueError(
                f"Unknown backend '{key}'."
            )

        return cls._BACKENDS[key]

    @classmethod
    def list_backends(cls) -> list[str]:
        """
        Return registered backend names.
        """

        return sorted(cls._BACKENDS.keys())