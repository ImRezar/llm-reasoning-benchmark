import random

import numpy as np
import torch

from pathlib import Path
import subprocess

def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def _repository_root() -> Path | None:
    """
    Locate the Git repository containing the installed project.

    This does not depend on the notebook's current working directory.
    """

    current_file = (
        Path(__file__)
        .resolve()
    )

    # utils/reproducibility.py
    #   ↓
    # utils
    #   ↓
    # llm_reasoning_benchmark
    #   ↓
    # src
    #   ↓
    # repository root

    candidate = (
        current_file
        .parents[3]
    )

    if (
        candidate
        / ".git"
    ).exists():

        return candidate

    try:
        result = subprocess.run(
            [
                "git",
                "-C",
                str(candidate),
                "rev-parse",
                "--show-toplevel",
            ],
            capture_output=True,
            text=True,
            check=True,
        )

        return Path(
            result.stdout.strip()
        )

    except (
        subprocess.CalledProcessError,
        FileNotFoundError,
    ):
        return None