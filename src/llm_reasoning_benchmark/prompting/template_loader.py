"""
Utilities for loading prompt templates.
"""

from pathlib import Path


_TEMPLATE_DIR = (
    Path(__file__).resolve().parent.parent
    / "templates"
)


def load_template(name: str) -> str:
    """
    Load a prompt template by name.
    """

    template_path = _TEMPLATE_DIR / f"{name}.txt"

    return template_path.read_text(
        encoding="utf-8"
    )