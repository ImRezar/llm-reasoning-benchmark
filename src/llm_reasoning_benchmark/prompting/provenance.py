"""
Prompt provenance utilities.

These helpers identify the exact prompt assets used by an experiment
without freezing or hard-coding a prompt version. The content hash is
derived from the files that are actually used at runtime.
"""

from __future__ import annotations

import hashlib
from pathlib import Path


_TEMPLATE_ROOT = (
    Path(__file__).resolve().parent.parent
    / "templates"
)

_BOT_ROOT = (
    Path(__file__).resolve().parent
    / "buffer_of_thought"
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def _file_record(
    path: Path,
) -> dict[str, object]:
    package_root = (
        Path(__file__).resolve().parent.parent
    )

    relative_path = path.relative_to(
        package_root
    )

    return {
        "path": str(relative_path),
        "sha256": _sha256_file(path),
        "size_bytes": path.stat().st_size,
    }


def _combined_hash(
    records: list[dict[str, object]],
) -> str:
    digest = hashlib.sha256()

    for record in records:
        digest.update(
            str(
                record["path"]
            ).encode("utf-8")
        )

        digest.update(
            str(
                record["sha256"]
            ).encode("utf-8")
        )

    return digest.hexdigest()


def template_provenance(
    method: str,
    answer_types: list[str],
) -> dict[str, object]:
    """
    Return content-derived provenance for the prompt assets used
    by an experiment.

    Standard prompting strategies hash the relevant static template
    files.

    Buffer-of-Thought hashes the prompt constants, workflow, buffer,
    and answer-type-aware final templates because they jointly
    determine the prompts presented to the model.
    """

    normalized_types = sorted(
        set(answer_types)
    )

    records: list[
        dict[str, object]
    ] = []

    if method == "buffer_of_thought":

        candidate_paths = [
            _BOT_ROOT / "prompts.py",
            _BOT_ROOT / "workflow.py",
            _BOT_ROOT / "buffer.json",

            (
                _TEMPLATE_ROOT
                / "buffer_of_thought_final"
                / "numeric.txt"
            ),

            (
                _TEMPLATE_ROOT
                / "buffer_of_thought_final"
                / "multiple_choice.txt"
            ),

            (
                _TEMPLATE_ROOT
                / "buffer_of_thought_final"
                / "yes_no.txt"
            ),

            (
                _TEMPLATE_ROOT
                / "buffer_of_thought_final"
                / "true_false_unknown.txt"
            ),
        ]

    else:

        candidate_paths = [
            (
                _TEMPLATE_ROOT
                / method
                / f"{answer_type}.txt"
            )
            for answer_type in normalized_types
        ]

    for path in candidate_paths:

        if not path.exists():
            raise FileNotFoundError(
                "Prompt provenance asset does not exist: "
                f"{path}"
            )

        records.append(
            _file_record(path)
        )

    return {
        "method": method,
        "answer_types": normalized_types,
        "content_sha256": _combined_hash(
            records
        ),
        "assets": records,
    }