#!/usr/bin/env python3
"""Build fixed benchmark manifests before official experimentation."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Disable Hugging Face Hub download progress before importing any
# Hugging Face packages. This affects display only; it does not change
# dataset contents, caching, or loading behavior.
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from datasets.utils.logging import disable_progress_bar

disable_progress_bar()

from llm_reasoning_benchmark.benchmark import BenchmarkBuilder
from llm_reasoning_benchmark.data.registry import DATASET_REGISTRY


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", nargs="+", required=True)
    parser.add_argument("--size", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="benchmark_splits")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    for dataset_name in args.dataset:
        dataset = DATASET_REGISTRY[dataset_name]()
        split = BenchmarkBuilder(
            dataset,
            seed=args.seed,
        ).build(
            size=args.size,
            output_directory=args.output_dir,
        )

        print(
            f"{dataset_name}: "
            f"selected={split.size} "
            f"version={split.version}"
        )


if __name__ == "__main__":
    main()
