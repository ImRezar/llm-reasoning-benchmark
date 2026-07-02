"""
Generation configuration shared by all models.
"""

from __future__ import annotations

from dataclasses import dataclass

@dataclass(slots=True, frozen = True)
class GenerationConfig:
    """"
    Immutable configuration for text generation.
    """

    temperature: float = 0.0
    top_p: float = 1.0
   #top_k: int = 0
    max_new_tokens: int = 512
    do_sample: bool = False

    random_seed: int = 42

    #Used by self-consistency
    num_samples:int = 1