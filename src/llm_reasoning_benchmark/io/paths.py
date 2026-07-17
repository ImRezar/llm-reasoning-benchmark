"""
Path utilities for experiment outputs
"""

from __future__ import annotations

from pathlib import Path

DEFAULT_RESULTS_DIR = Path("results")

def ensure_directory(
        path : Path,
) -> Path:
    """
    Create a directory if it doesn't already exist
    """

    path.mkdir(
        parents= True,
        exist_ok= True
    )

    return path