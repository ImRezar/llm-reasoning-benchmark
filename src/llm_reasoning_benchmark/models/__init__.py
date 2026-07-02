"""
Model interfaces.
"""

from .generation_config import GenerationConfig
from .generation_result import GenerationResult
from .interface import BaseModel

__all__ = [
    "GenerationConfig",
    "GenerationResult",
    "BaseModel",
]