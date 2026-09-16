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
    top_k: int | None = None
    max_new_tokens: int = 512
    do_sample: bool = False

    random_seed: int = 42

    # Whether to force deterministic PyTorch algorithms.
    # Keep False for performance-sensitive experiments.
    deterministic: bool = False

    # Used by self-consistency
    num_samples: int = 1

    enable_thinking: bool = False

    def __post_init__(self) -> None:
        """
        Guard against self-consistency being silently degraded to a
        single deterministic run. If num_samples > 1 is requested but
        sampling isn't actually enabled (do_sample=False), or
        temperature <= 0.0 (which collapses sampling to greedy
        decoding regardless of do_sample), every "sample" generated
        would be byte-identical -- self-consistency's majority vote
        becomes meaningless while still being reported as if it ran
        correctly. Raising here catches this at config-construction
        time, wherever the config is built.
        """

        if self.num_samples > 1 and not self.do_sample:
            raise ValueError(
                f"num_samples={self.num_samples} requires do_sample=True; "
                "with do_sample=False, generation is deterministic greedy "
                "decoding, so every sample would be identical and "
                "self-consistency's majority vote would be meaningless. "
                "Set do_sample=True and temperature > 0."
            )

        if self.num_samples > 1 and self.temperature <= 0.0:
            raise ValueError(
                f"num_samples={self.num_samples} requires temperature > 0; "
                "temperature=0.0 makes even sampled generation "
                "deterministic, so every sample would be identical and "
                "self-consistency's majority vote would be meaningless."
            )
