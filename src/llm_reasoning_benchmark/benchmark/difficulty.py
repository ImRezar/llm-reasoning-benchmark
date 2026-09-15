"""
Difficulty analysis and fixed-benchmark selection helpers.
"""

from __future__ import annotations

import csv
import json
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from statistics import mean
from typing import Any

from ..data.question import Question

NUMERIC_BUCKET_NAMES = ("easy", "medium", "hard")
NUMERIC_BUCKET_PROPORTIONS = (0.125, 0.25, 0.625)

# Canonical dataset keys that should bypass difficulty ranking entirely
# (no metadata proxy, no external split -- plain random sample is fine
# because the dataset is adversarially constructed / uniformly hard).
EXCLUDED_FROM_DIFFICULTY = {
    "csqa2",
}

# Canonical dataset keys that should use a categorical proxy.
CATEGORICAL_DATASETS = {
    "gsm_plus",
}

# Difficulty filtering is performed only on the evaluation split.
# Training examples must never contribute to the difficulty-selection
# population for the five metadata-based datasets.
DIFFICULTY_FILTER_DATASETS = {
    "gsm8k",
    "gsm_plus",
    "math",
    "proofwriter",
}

EVALUATION_SPLITS = {
    "test",
    "validation",
}

# Canonical dataset keys whose difficulty bucket comes from an external,
# pre-computed oracle-filtering CSV (id -> bucket) rather than a
# metadata proxy. Produced by the oracle-filtering pipeline for
# datasets with no usable native difficulty field.
FIXED_SPLIT_FILENAMES = {
    "reclor": "reclor_final_split_10_20_50.csv",
    "logicqa2": "logicqa2_final_split_10_20_50.csv",
    "commonsenseqa": "commonsenseqa_final_split_10_20_50.csv",
}

FIXED_SPLIT_DATASETS = set(FIXED_SPLIT_FILENAMES.keys())

# CSV files live alongside question.py, i.e.
# src/llm_reasoning_benchmark/data/<filename>.csv
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Exact aliases observed in the current repository / Hugging Face dataset IDs.
DATASET_ALIASES = {
    "gsm8k": "gsm8k",
    "openai/gsm8k": "gsm8k",
    "gsm_plus": "gsm_plus",
    "gsm-plus": "gsm_plus",
    "qintongli/gsm-plus": "gsm_plus",
    "qintongli/gsm_plus": "gsm_plus",
    "math": "math",
    "competition_math": "math",
    "jeggers/competition_math": "math",
    "proofwriter": "proofwriter",
    "tasksource/proofwriter": "proofwriter",
    "strategyqa": "strategyqa",
    "tasksource/strategy-qa": "strategyqa",
    "commonsenseqa": "commonsenseqa",
    "tau/commonsense_qa": "commonsenseqa",
    "commonsense_qa": "commonsenseqa",
    "commonsense_qa_2.0": "csqa2",
    "commonsenseqa_2.0": "csqa2",
    "tasksource/commonsense_qa_2.0": "csqa2",
    "csqa2": "csqa2",
    "reclor": "reclor",
    "sxiong/reclor": "reclor",
    "logicqa2": "logicqa2",
    "logiqa2": "logicqa2",
    "datatune/logiqa2.0": "logicqa2",
    "datatune/logicqa2.0": "logicqa2",
}


@dataclass(slots=True)
class DifficultyRecord:
    """
    Per-question difficulty observation.
    """

    question: Question
    proxy_kind: str
    proxy_field_used: str | None
    proxy_value: float | int | str | None
    secondary_value: int | float | None = None
    field_missing: bool = False
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question.id,
            "dataset": self.question.dataset,
            "split": self.question.split,
            "proxy_kind": self.proxy_kind,
            "proxy_field_used": self.proxy_field_used,
            "proxy_value": self.proxy_value,
            "secondary_value": self.secondary_value,
            "field_missing": self.field_missing,
            "notes": self.notes,
        }


@dataclass(slots=True)
class DifficultySummary:
    """
    Dataset-level difficulty summary.
    """

    dataset: str
    total_pool_size: int
    proxy_kind: str
    proxy_field_used: str | None
    selection_strategy: str
    bucket_counts: dict[str, int] = field(default_factory=dict)
    category_histogram: dict[str, int] = field(default_factory=dict)
    proxy_min: float | int | None = None
    proxy_max: float | int | None = None
    proxy_mean: float | None = None
    field_missing: bool = False
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "total_pool_size": self.total_pool_size,
            "proxy_kind": self.proxy_kind,
            "proxy_field_used": self.proxy_field_used,
            "selection_strategy": self.selection_strategy,
            "bucket_counts": self.bucket_counts,
            "category_histogram": self.category_histogram,
            "proxy_min": self.proxy_min,
            "proxy_max": self.proxy_max,
            "proxy_mean": self.proxy_mean,
            "field_missing": self.field_missing,
            "notes": self.notes,
        }

    def to_row(self) -> dict[str, str]:
        return {
            "dataset": self.dataset,
            "pool_size": str(self.total_pool_size),
            "proxy_kind": self.proxy_kind,
            "proxy_field_used": self.proxy_field_used or "",
            "selection_strategy": self.selection_strategy,
            "bucket_counts": json.dumps(
                self.bucket_counts,
                ensure_ascii=False,
            ),
            "category_histogram": json.dumps(
                self.category_histogram,
                ensure_ascii=False,
            ),
            "min_proxy": "" if self.proxy_min is None else str(self.proxy_min),
            "max_proxy": "" if self.proxy_max is None else str(self.proxy_max),
            "mean_proxy": "" if self.proxy_mean is None else str(self.proxy_mean),
            "field_missing": str(self.field_missing),
            "notes": " | ".join(self.notes),
        }


def canonical_dataset_name(name: str | None) -> str:
    """
    Convert a raw dataset identifier into the canonical internal dataset key.
    """

    raw = (name or "").strip().lower()

    if raw in DATASET_ALIASES:
        return DATASET_ALIASES[raw]

    base = raw.split("/")[-1]
    if base in DATASET_ALIASES:
        return DATASET_ALIASES[base]

    base = base.replace("-", "_").replace(".", "_")
    if base in DATASET_ALIASES:
        return DATASET_ALIASES[base]

    return base


@lru_cache(maxsize=None)
def _load_fixed_split_bucket_map(
    dataset_name: str,
) -> dict[str, str]:
    """
    Read the oracle-filtered id -> difficulty bucket mapping for a
    dataset that uses a fixed external split (ReClor, LogiQA 2.0,
    CommonsenseQA) rather than a computable metadata proxy. Only the
    'id' and 'bucket' columns are read; every other column produced by
    the oracle-filtering pipeline (difficulty_score, error_count, etc.)
    is ignored here.
    """

    filename = FIXED_SPLIT_FILENAMES[dataset_name]
    path = DATA_DIR / filename

    bucket_by_id: dict[str, str] = {}

    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            bucket_by_id[row["id"]] = row["bucket"]

    return bucket_by_id


def _allocate_counts(
    total: int,
    proportions: tuple[float, ...],
) -> list[int]:
    """
    Allocate integer counts using the requested proportions.
    """

    if total <= 0:
        return [0 for _ in proportions]

    raw = [total * proportion for proportion in proportions]
    counts = [int(math.floor(value)) for value in raw]

    remainder = total - sum(counts)

    fractional_parts = [
        (index, raw_value - floor_value)
        for index, (raw_value, floor_value) in enumerate(
            zip(raw, counts)
        )
    ]

    fractional_parts.sort(
        key=lambda item: (
            -item[1],
            item[0],
        )
    )

    for index in range(remainder):
        bucket_index = fractional_parts[index % len(fractional_parts)][0]
        counts[bucket_index] += 1

    return counts


def _metadata(question: Question) -> dict[str, Any]:
    return question.metadata or {}


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


def _extract_first_int(value: Any) -> int | None:
    """
    Extract the first integer from a value such as
    'Level 3', '3', or 3.
    """

    if value is None:
        return None

    if isinstance(value, bool):
        return None

    if isinstance(value, (int, float)):
        return int(value)

    text = _as_text(value).strip()
    if not text:
        return None

    match = re.search(r"\d+", text)
    if match is None:
        return None

    return int(match.group(0))


def _count_nonempty_lines_before_marker(
    text: str,
    marker: str = "####",
) -> int:
    prefix = text.split(marker, 1)[0]
    return len(
        [
            line
            for line in prefix.splitlines()
            if line.strip()
        ]
    )


def _count_sequence_items(value: Any) -> int:
    if value is None:
        return 0

    if isinstance(value, (list, tuple, set)):
        return len(value)

    if isinstance(value, dict):
        return len(value)

    if isinstance(value, str):
        text = value.strip()
        if not text:
            return 0
        if "\n" in text:
            return len(
                [
                    line
                    for line in text.splitlines()
                    if line.strip()
                ]
            )
        return 1

    return 1


def _numeric_proxy_value(value: Any) -> float:
    if value is None:
        return float("inf")

    if isinstance(value, (int, float)):
        return float(value)

    try:
        return float(value)
    except (TypeError, ValueError):
        return float("inf")


def extract_record(question: Question) -> DifficultyRecord:
    """
    Extract a difficulty proxy record for one question.
    """

    dataset_name = canonical_dataset_name(question.dataset)
    metadata = _metadata(question)

    if dataset_name == "gsm8k":
        raw_solution = metadata.get("reference_solution")
        proxy_field_used = "reference_solution"
        field_missing = False
        notes: list[str] = []

        if raw_solution is None:
            raw_solution = metadata.get("solution")
            proxy_field_used = "solution"
            if raw_solution is not None:
                field_missing = True
                notes.append(
                    "Missing expected field 'reference_solution'; used 'solution' instead."
                )
            else:
                raw_solution = question.answer
                proxy_field_used = "question.answer"
                field_missing = True
                notes.append(
                    "Missing expected field 'reference_solution'; fell back to question.answer."
                )

        raw_solution_text = _as_text(raw_solution)
        proxy_value = len(
            re.findall(
                r"<<[^<>]+>>",
                raw_solution_text,
            )
        )
        secondary_value = _count_nonempty_lines_before_marker(
            raw_solution_text
        )

        return DifficultyRecord(
            question=question,
            proxy_kind="numeric",
            proxy_field_used=proxy_field_used,
            proxy_value=proxy_value,
            secondary_value=secondary_value,
            field_missing=field_missing,
            notes=notes,
        )

    if dataset_name == "gsm_plus":
        category = metadata.get("perturbation_type")
        proxy_field_used = "perturbation_type"
        field_missing = False
        notes: list[str] = []

        if category is None:
            category = metadata.get("type")
            proxy_field_used = "type"
            if category is not None:
                field_missing = True
                notes.append(
                    "Missing expected field 'perturbation_type'; used 'type' instead."
                )
            else:
                field_missing = True
                notes.append(
                    "Missing expected field 'perturbation_type'."
                )

        category_text = _as_text(category).strip() or None

        return DifficultyRecord(
            question=question,
            proxy_kind="categorical",
            proxy_field_used=proxy_field_used,
            proxy_value=category_text,
            secondary_value=None,
            field_missing=field_missing,
            notes=notes,
        )

    if dataset_name == "math":
        level = metadata.get("level")
        proxy_field_used = "level"
        field_missing = False
        notes: list[str] = []

        if level is None:
            level = metadata.get("difficulty")
            proxy_field_used = "difficulty"
            if level is not None:
                field_missing = True
                notes.append(
                    "Missing expected field 'level'; used 'difficulty' instead."
                )
            else:
                field_missing = True
                notes.append(
                    "Missing expected field 'level'."
                )

        proxy_value = _extract_first_int(level)

        if proxy_value is None:
            proxy_value = 0
            field_missing = True
            notes.append(
                f"Could not parse numeric difficulty from {level!r}; defaulted to 0."
            )

        return DifficultyRecord(
            question=question,
            proxy_kind="numeric",
            proxy_field_used=proxy_field_used,
            proxy_value=proxy_value,
            secondary_value=None,
            field_missing=field_missing,
            notes=notes,
        )

    if dataset_name == "proofwriter":
        # proof_depth is checked first: it's the field name the
        # project's actual ProofWriter loader (proofwriter.py) sets.
        # QDep/depth are kept as fallbacks for other ProofWriter
        # mirrors/sources that might expose the raw dataset field name
        # instead. Checking proof_depth first avoids logging a
        # "missing field" false positive on every single record.
        depth = metadata.get("proof_depth")
        proxy_field_used = "proof_depth"
        field_missing = False
        notes: list[str] = []

        if depth is None:
            depth = metadata.get("QDep")
            proxy_field_used = "QDep"
            if depth is None:
                depth = metadata.get("depth")
                proxy_field_used = "depth"
            if depth is not None:
                field_missing = True
                notes.append(
                    "Missing expected field 'proof_depth'; used fallback depth field."
                )
            else:
                field_missing = True
                notes.append(
                    "Missing expected field 'proof_depth'."
                )

        proxy_value = _extract_first_int(depth)

        if proxy_value is None:
            proxy_value = 0
            field_missing = True
            notes.append(
                f"Could not parse numeric depth from {depth!r}; defaulted to 0."
            )

        return DifficultyRecord(
            question=question,
            proxy_kind="numeric",
            proxy_field_used=proxy_field_used,
            proxy_value=proxy_value,
            secondary_value=None,
            field_missing=field_missing,
            notes=notes,
        )

    if dataset_name == "strategyqa":
        decomposition = metadata.get("decomposition")
        proxy_field_used = "decomposition"
        field_missing = False
        notes: list[str] = []

        if decomposition is None:
            decomposition = metadata.get("question_decomposition")
            proxy_field_used = "question_decomposition"
        if decomposition is None:
            decomposition = metadata.get("steps")
            proxy_field_used = "steps"
        if decomposition is None:
            decomposition = metadata.get("facts")
            proxy_field_used = "facts"
        if decomposition is None:
            decomposition = metadata.get("evidence")
            proxy_field_used = "evidence"

        if decomposition is None:
            field_missing = True
            notes.append(
                "Missing expected decomposition/facts field."
            )

        proxy_value = _count_sequence_items(decomposition)

        return DifficultyRecord(
            question=question,
            proxy_kind="numeric",
            proxy_field_used=proxy_field_used,
            proxy_value=proxy_value,
            secondary_value=None,
            field_missing=field_missing,
            notes=notes,
        )

    if dataset_name in FIXED_SPLIT_DATASETS:
        bucket_map = _load_fixed_split_bucket_map(dataset_name)
        bucket = bucket_map.get(str(question.id))

        if bucket is None:
            return DifficultyRecord(
                question=question,
                proxy_kind="fixed_split",
                proxy_field_used="external_csv_bucket",
                proxy_value=None,
                secondary_value=None,
                field_missing=True,
                notes=[
                    "Question id not present in the fixed-split CSV "
                    f"({FIXED_SPLIT_FILENAMES[dataset_name]}); not part "
                    "of the oracle-filtered benchmark selection."
                ],
            )

        return DifficultyRecord(
            question=question,
            proxy_kind="fixed_split",
            proxy_field_used="external_csv_bucket",
            proxy_value=bucket,
            secondary_value=None,
            field_missing=False,
            notes=[],
        )

    if dataset_name in EXCLUDED_FROM_DIFFICULTY:
        return DifficultyRecord(
            question=question,
            proxy_kind="excluded",
            proxy_field_used=None,
            proxy_value=None,
            secondary_value=None,
            field_missing=False,
            notes=[
                "Excluded from difficulty-ranking pass."
            ],
        )

    return DifficultyRecord(
        question=question,
        proxy_kind="excluded",
        proxy_field_used=None,
        proxy_value=None,
        secondary_value=None,
        field_missing=True,
        notes=[
            "No difficulty proxy defined for this dataset."
        ],
    )


def analyse_questions(
    dataset_name: str,
    questions: list[Question],
) -> tuple[DifficultySummary, list[DifficultyRecord]]:
    """
    Build the summary and per-question proxy records.
    """

    normalized = canonical_dataset_name(dataset_name)

    if normalized in DIFFICULTY_FILTER_DATASETS:
        questions = [
            question
            for question in questions
            if question.split in EVALUATION_SPLITS
        ]

        if not questions:
            raise ValueError(
                f"No evaluation-split questions available for {normalized}; "
                "expected test or validation examples."
            )

    records = [
        extract_record(question)
        for question in questions
    ]

    field_missing = any(
        record.field_missing
        for record in records
    )

    notes: list[str] = []
    for record in records:
        for note in record.notes:
            if note not in notes:
                notes.append(note)

    if normalized in CATEGORICAL_DATASETS:
        category_histogram = Counter(
            _as_text(record.proxy_value).strip()
            for record in records
            if record.proxy_value is not None
        )
        bucket_counts = dict(
            sorted(
                category_histogram.items(),
                key=lambda item: (
                    -item[1],
                    item[0],
                ),
            )
        )

        proxy_field_used = next(
            (
                record.proxy_field_used
                for record in records
                if record.proxy_field_used is not None
            ),
            None,
        )

        summary = DifficultySummary(
            dataset=normalized,
            total_pool_size=len(records),
            proxy_kind="categorical",
            proxy_field_used=proxy_field_used,
            selection_strategy="category_stratified",
            bucket_counts=bucket_counts,
            category_histogram=dict(category_histogram),
            proxy_min=None,
            proxy_max=None,
            proxy_mean=None,
            field_missing=field_missing,
            notes=notes,
        )
        return summary, records

    if normalized in FIXED_SPLIT_DATASETS:
        matched = [
            record
            for record in records
            if record.proxy_value is not None
        ]
        unmatched_count = len(records) - len(matched)

        bucket_histogram = Counter(
            _as_text(record.proxy_value).strip()
            for record in matched
        )
        bucket_counts = {
            name: bucket_histogram.get(name, 0)
            for name in NUMERIC_BUCKET_NAMES
        }
        if unmatched_count:
            bucket_counts["unmatched"] = unmatched_count

        summary_notes = list(notes)
        if unmatched_count:
            summary_notes.append(
                f"{unmatched_count} question(s) had no entry in the "
                "fixed-split CSV and were excluded from the bucket counts."
            )

        summary = DifficultySummary(
            dataset=normalized,
            total_pool_size=len(records),
            proxy_kind="fixed_split",
            proxy_field_used="external_csv_bucket",
            selection_strategy="fixed_external_split",
            bucket_counts=bucket_counts,
            category_histogram={},
            proxy_min=None,
            proxy_max=None,
            proxy_mean=None,
            field_missing=field_missing,
            notes=summary_notes,
        )
        return summary, records

    if normalized in EXCLUDED_FROM_DIFFICULTY:
        summary = DifficultySummary(
            dataset=normalized,
            total_pool_size=len(records),
            proxy_kind="excluded",
            proxy_field_used=None,
            selection_strategy="deterministic_sample",
            bucket_counts={
                "unranked": len(records),
            },
            category_histogram={},
            proxy_min=None,
            proxy_max=None,
            proxy_mean=None,
            field_missing=field_missing,
            notes=notes,
        )
        return summary, records

    numeric_values = [
        _numeric_proxy_value(record.proxy_value)
        for record in records
        if record.proxy_value is not None
    ]

    ordered_records = sorted(
        records,
        key=lambda record: (
            _numeric_proxy_value(record.proxy_value),
            str(record.question.id),
        ),
    )

    easy_group, medium_group, hard_group = _group_numeric_records(
        ordered_records
    )

    bucket_counts = {
        "easy": len(easy_group),
        "medium": len(medium_group),
        "hard": len(hard_group),
    }

    naive_bucket_counts = dict(
        zip(
            NUMERIC_BUCKET_NAMES,
            _allocate_counts(
                len(ordered_records),
                NUMERIC_BUCKET_PROPORTIONS,
            ),
        )
    )

    numeric_notes = list(notes)
    if bucket_counts != naive_bucket_counts:
        numeric_notes.append(
            "Value-consistent grouping (proxy values are never split "
            "across bucket boundaries, so all items sharing the same "
            f"difficulty value stay together) produced bucket sizes "
            f"{bucket_counts} instead of the naive proportional target "
            f"{naive_bucket_counts}. This reflects the actual "
            "distribution of the difficulty proxy rather than a forced "
            "12.5/25/62.5 split, and is expected for low-cardinality or "
            "skewed proxies (e.g. MATH levels, ProofWriter depth)."
        )

    proxy_field_used = next(
        (
            record.proxy_field_used
            for record in ordered_records
            if record.proxy_field_used is not None
        ),
        None,
    )

    summary = DifficultySummary(
        dataset=normalized,
        total_pool_size=len(records),
        proxy_kind="numeric",
        proxy_field_used=proxy_field_used,
        selection_strategy="quantile_ranked",
        bucket_counts=bucket_counts,
        category_histogram={},
        proxy_min=min(numeric_values) if numeric_values else None,
        proxy_max=max(numeric_values) if numeric_values else None,
        proxy_mean=mean(numeric_values) if numeric_values else None,
        field_missing=field_missing,
        notes=numeric_notes,
    )
    return summary, records


def _group_numeric_records(
    ordered_records: list[DifficultyRecord],
) -> tuple[
    list[DifficultyRecord],
    list[DifficultyRecord],
    list[DifficultyRecord],
]:
    """
    Split numeric records into easy, medium, and hard groups using
    VALUE-consistent quantile cuts, not position-based cuts.

    ordered_records must already be sorted ascending by proxy value.
    Records that share the exact same proxy value are always kept in
    the same bucket -- e.g. all MATH Level-3 items land together,
    rather than being arbitrarily split across "medium"/"hard" by
    question-id tiebreak. Because of this, actual bucket sizes may
    deviate from the naive 12.5/25/62.5 proportional target when the
    proxy is low-cardinality or heavily skewed (see the deviation note
    logged in analyse_questions); the alternative -- silently padding
    a thin "hard" bucket with items that don't actually meet the
    threshold -- would misrepresent the data.
    """

    if not ordered_records:
        return [], [], []

    total = len(ordered_records)
    target_counts = _allocate_counts(total, NUMERIC_BUCKET_PROPORTIONS)
    easy_target = target_counts[0]
    medium_target = easy_target + target_counts[1]

    value_groups: list[list[DifficultyRecord]] = []
    current_value: float | None = None
    current_group: list[DifficultyRecord] = []

    for record in ordered_records:
        value = _numeric_proxy_value(record.proxy_value)
        if current_value is None or value != current_value:
            if current_group:
                value_groups.append(current_group)
            current_value = value
            current_group = [record]
        else:
            current_group.append(record)

    if current_group:
        value_groups.append(current_group)

    easy: list[DifficultyRecord] = []
    medium: list[DifficultyRecord] = []
    hard: list[DifficultyRecord] = []

    cumulative = 0
    for group in value_groups:
        midpoint = cumulative + len(group) / 2
        if midpoint <= easy_target:
            easy.extend(group)
        elif midpoint <= medium_target:
            medium.extend(group)
        else:
            hard.extend(group)
        cumulative += len(group)

    return easy, medium, hard


def _sample_records(
    rng: random.Random,
    pool: list[DifficultyRecord],
    count: int,
) -> list[DifficultyRecord]:
    if count <= 0 or not pool:
        return []

    count = min(count, len(pool))
    if count == len(pool):
        return list(pool)

    return rng.sample(pool, count)


def _sort_selected_numeric(
    records: list[DifficultyRecord],
) -> list[DifficultyRecord]:
    return sorted(
        records,
        key=lambda record: (
            _numeric_proxy_value(record.proxy_value),
            str(record.question.id),
        ),
    )


def _sort_selected_categorical(
    records: list[DifficultyRecord],
) -> list[DifficultyRecord]:
    return sorted(
        records,
        key=lambda record: (
            _as_text(record.proxy_value).strip(),
            str(record.question.id),
        ),
    )


def select_records(
    dataset_name: str,
    records: list[DifficultyRecord],
    size: int,
    seed: int = 42,
) -> list[DifficultyRecord]:
    """
    Deterministically select records for the benchmark split.
    """

    if size <= 0 or not records:
        return []

    normalized = canonical_dataset_name(dataset_name)
    target_size = min(size, len(records))
    rng = random.Random(seed)

    if normalized in FIXED_SPLIT_DATASETS:
        matched = [
            record
            for record in records
            if record.proxy_value is not None
        ]

        bucket_order = {
            name: index
            for index, name in enumerate(NUMERIC_BUCKET_NAMES)
        }

        ordered = sorted(
            matched,
            key=lambda record: (
                bucket_order.get(
                    _as_text(record.proxy_value).strip(),
                    99,
                ),
                str(record.question.id),
            ),
        )

        return ordered[:target_size]

    if normalized in EXCLUDED_FROM_DIFFICULTY:
        return rng.sample(
            records,
            target_size,
        )

    if normalized in CATEGORICAL_DATASETS:
        grouped: dict[str, list[DifficultyRecord]] = defaultdict(list)

        for record in records:
            category = _as_text(record.proxy_value).strip() or "UNKNOWN"
            grouped[category].append(record)

        ordered_categories = sorted(
            grouped.keys(),
            key=lambda category: (
                -len(grouped[category]),
                category,
            ),
        )

        proportions = tuple(
            len(grouped[category]) / len(records)
            for category in ordered_categories
        )
        counts = _allocate_counts(
            target_size,
            proportions,
        )

        selected: list[DifficultyRecord] = []
        selected_ids: set[str] = set()

        for category, count in zip(ordered_categories, counts):
            pool = grouped[category]
            sample = _sample_records(rng, pool, count)
            selected.extend(sample)
            selected_ids.update(record.question.id for record in sample)

        if len(selected) < target_size:
            remaining_by_category = [
                grouped[category]
                for category in ordered_categories
            ]

            for pool in remaining_by_category:
                remaining = [
                    record
                    for record in pool
                    if record.question.id not in selected_ids
                ]
                if not remaining:
                    continue

                deficit = target_size - len(selected)
                take = min(deficit, len(remaining))
                sample = _sample_records(rng, remaining, take)
                selected.extend(sample)
                selected_ids.update(record.question.id for record in sample)

                if len(selected) >= target_size:
                    break

        selected = _sort_selected_categorical(selected)
        return selected[:target_size]

    ordered_records = sorted(
        records,
        key=lambda record: (
            _numeric_proxy_value(record.proxy_value),
            str(record.question.id),
        ),
    )

    easy_group, medium_group, hard_group = _group_numeric_records(
        ordered_records
    )

    target_counts = _allocate_counts(
        target_size,
        NUMERIC_BUCKET_PROPORTIONS,
    )

    selected: list[DifficultyRecord] = []
    selected_ids: set[str] = set()

    group_order = [
        ("easy", easy_group, target_counts[0]),
        ("medium", medium_group, target_counts[1]),
        ("hard", hard_group, target_counts[2]),
    ]

    for _, group, count in group_order:
        sample = _sample_records(rng, group, count)
        selected.extend(sample)
        selected_ids.update(record.question.id for record in sample)

    if len(selected) < target_size:
        for _, group, _ in reversed(group_order):
            remaining = [
                record
                for record in group
                if record.question.id not in selected_ids
            ]
            if not remaining:
                continue

            deficit = target_size - len(selected)
            take = min(deficit, len(remaining))
            sample = _sample_records(rng, remaining, take)
            selected.extend(sample)
            selected_ids.update(record.question.id for record in sample)

            if len(selected) >= target_size:
                break

    if len(selected) < target_size:
        remaining = [
            record
            for record in ordered_records
            if record.question.id not in selected_ids
        ]
        deficit = target_size - len(selected)
        sample = _sample_records(rng, remaining, deficit)
        selected.extend(sample)

    selected = _sort_selected_numeric(selected)
    return selected[:target_size]
