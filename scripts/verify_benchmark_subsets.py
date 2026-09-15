#!/usr/bin/env python3

from __future__ import annotations

import json
from pathlib import Path


BENCHMARK_DIR = Path("benchmark_splits")
SUBSET_DIR = BENCHMARK_DIR / "subsets"

DATASETS = (
    "gsm8k",
    "gsm_plus",
    "math",
    "commonsenseqa",
    "strategyqa",
    "csqa2",
    "reclor",
    "logicqa2",
    "proofwriter",
)


EXPECTED_SUBSETS = {
    "first_20": 20,
    "second_20": 20,
    "third_20": 20,
    "final_20": 20,
    "first_40": 40,
    "second_40": 40,
}


def load_ids(path: Path) -> list[str]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)["ids"]


def main() -> None:
    for dataset in DATASETS:
        parent_ids = load_ids(
            BENCHMARK_DIR / f"{dataset}.json"
        )

        first_20 = load_ids(
            SUBSET_DIR / f"{dataset}_first_20.json"
        )
        second_20 = load_ids(
            SUBSET_DIR / f"{dataset}_second_20.json"
        )
        third_20 = load_ids(
            SUBSET_DIR / f"{dataset}_third_20.json"
        )
        final_20 = load_ids(
            SUBSET_DIR / f"{dataset}_final_20.json"
        )
        first_40 = load_ids(
            SUBSET_DIR / f"{dataset}_first_40.json"
        )
        second_40 = load_ids(
            SUBSET_DIR / f"{dataset}_second_40.json"
        )

        subsets = {
            "first_20": first_20,
            "second_20": second_20,
            "third_20": third_20,
            "final_20": final_20,
            "first_40": first_40,
            "second_40": second_40
        }

        for name, expected_size in EXPECTED_SUBSETS.items():
            ids = subsets[name]

            if len(ids) != expected_size:
                raise RuntimeError(
                    f"{dataset}/{name}: expected "
                    f"{expected_size}, found {len(ids)}"
                )

            if len(set(ids)) != len(ids):
                raise RuntimeError(
                    f"{dataset}/{name}: duplicate IDs"
                )

            expected = {
                "first_20": parent_ids[0:20],
                "second_20": parent_ids[20:40],
                "third_20": parent_ids[40:60],
                "final_20": parent_ids[60:80],
                "first_40": parent_ids[0:40],
                "second_40": parent_ids[40:80],
            }[name]

            if ids != expected:
                raise RuntimeError(
                    f"{dataset}/{name}: IDs do not exactly match "
                    "the corresponding parent slice"
                )

        combined = (
            first_20
            + second_20
            + third_20
            + final_20
        )

        if combined != parent_ids:
            raise RuntimeError(
                f"{dataset}: four 20-question subsets do not "
                "reconstruct the parent benchmark exactly"
            )

        if first_40 != first_20 + second_20:
            raise RuntimeError(
                f"{dataset}: first_40 != first_20 + second_20"
            )

        if second_40 != third_20 + final_20:
            raise RuntimeError(
                f"{dataset}: second_40 != third_20 + final_20"
            )

        print(
            f"{dataset}: PASS — "
            "80 = 20 + 20 + 20 + 20; "
            "first_40 = first_20 + second_20"
        )

    print("All benchmark subsets verified.")


if __name__ == "__main__":
    main()