"""
Utilities for loading prompt templates.
"""

from __future__ import annotations

from pathlib import Path

_TEMPLATE_DIR = (
    Path(__file__).resolve().parent.parent
    / "templates"
)


def load_template(
    method: str,
    answer_type: str,
) -> str:
    """
    Load a prompt template by (method, answer_type), e.g.
    load_template("cot", "multiple_choice") -> templates/cot/multiple_choice.txt

    answer_type is one of "numeric", "multiple_choice", "yes_no",
    "true_false_unknown" -- see answer_types.py.
    """

    template_path = (
        _TEMPLATE_DIR / method / f"{answer_type}.txt"
    )

    if not template_path.exists():
        raise FileNotFoundError(
            f"No template found for method={method!r}, "
            f"answer_type={answer_type!r} at {template_path}. "
            f"Expected one .txt file per answer type under "
            f"templates/{method}/."
        )

    return template_path.read_text(
        encoding="utf-8"
    )
