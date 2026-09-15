#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path


SUBSETS = {
    "first_20": (0, 20),
    "second_20": (20, 40),
    "third_20": (40, 60),
    "final_20": (60, 80),
    "first_40": (0, 40),
    "second_40": (40, 80),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create deterministic execution subsets from frozen "
            "80-question benchmark manifests."
        )
    )

    parser.add_argument(
        "--benchmark-dir",
        default="benchmark_splits",
    )

    parser.add_argument(
        "--output-dir",
        default="benchmark_splits/subsets",
    )

    parser.add_argument(
        "--dataset",
        nargs="+",
        required=True,
    )

    return parser.parse_args()


def load_manifest(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    args = parse_args()

    benchmark_dir = Path(args.benchmark_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for dataset in args.dataset:
        parent_path = benchmark_dir / f"{dataset}.json"

        if not parent_path.exists():
            raise RuntimeError(
                f"Parent benchmark does not exist: {parent_path}"
            )

        parent = load_manifest(parent_path)
        parent_ids = parent["ids"]

        if len(parent_ids) != 80:
            raise RuntimeError(
                f"{dataset}: parent benchmark must contain exactly "
                f"80 IDs; found {len(parent_ids)}"
            )

        if len(set(parent_ids)) != 80:
            raise RuntimeError(
                f"{dataset}: parent benchmark contains duplicate IDs"
            )

        for subset_name, (start, end) in SUBSETS.items():
            subset_ids = parent_ids[start:end]

            output = {
                "dataset": parent["dataset"],
                "split": parent["split"],
                "version": parent["version"],
                "ids": subset_ids,
                "metadata": {
                    "parent_benchmark": f"{dataset}.json",
                    "parent_version": parent["version"],
                    "parent_size": len(parent_ids),
                    "subset": subset_name,
                    "start_index": start,
                    "end_index": end,
                    "selection_method": (
                        "deterministic_slice_of_frozen_parent_benchmark"
                    ),
                },
            }

            output_path = (
                output_dir / f"{dataset}_{subset_name}.json"
            )

            with output_path.open(
                "w",
                encoding="utf-8",
            ) as handle:
                json.dump(
                    output,
                    handle,
                    indent=2,
                    ensure_ascii=False,
                )

            print(
                f"{dataset}: {subset_name} "
                f"→ {len(subset_ids)} IDs"
            )


if __name__ == "__main__":
    main()