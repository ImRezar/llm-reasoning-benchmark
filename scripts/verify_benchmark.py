#!/usr/bin/env python3

from pathlib import Path
import json


BENCHMARK_DIR = Path("benchmark_splits")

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


def main() -> None:
    for dataset in DATASETS:
        path = BENCHMARK_DIR / f"{dataset}.json"

        if not path.exists():
            raise RuntimeError(f"Missing benchmark: {path}")

        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)

        ids = data["ids"]

        if len(ids) != 80:
            raise RuntimeError(
                f"{dataset}: expected 80 IDs, found {len(ids)}"
            )

        if len(set(ids)) != 80:
            raise RuntimeError(
                f"{dataset}: duplicate question IDs detected"
            )

        if data["dataset"] != dataset:
            raise RuntimeError(
                f"{dataset}: manifest dataset field is "
                f"{data['dataset']!r}"
            )

        print(f"{dataset}: PASS — 80 unique IDs")

    print("All benchmark manifests verified.")


if __name__ == "__main__":
    main()