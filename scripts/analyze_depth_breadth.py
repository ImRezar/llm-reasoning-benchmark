#!/usr/bin/env python3
"""Analyze two persisted depth-vs-breadth result directories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare persisted depth and breadth evaluations."
    )
    parser.add_argument("--depth-dir", type=Path, required=True)
    parser.add_argument("--breadth-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def load_evaluation(path: Path) -> dict:
    with (path / "evaluation.json").open("r", encoding="utf-8") as file:
        data = json.load(file)
    return {
        "metrics": data.get("metrics", {}),
        "metadata": data.get("metadata", {}),
        "path": str(path),
    }


def main() -> None:
    args = parse_args()
    depth = load_evaluation(args.depth_dir)
    breadth = load_evaluation(args.breadth_dir)

    dm, bm = depth["metrics"], breadth["metrics"]
    dmeta, bmeta = depth["metadata"], breadth["metadata"]

    for key in (
        "ablation_id",
        "ablation_total_output_token_budget",
        "ablation_breadth_k",
        "ablation_per_sample_output_token_budget",
        "ablation_budget_allocation_is_matched",
    ):
        if dmeta.get(key) != bmeta.get(key):
            raise ValueError(
                f"Depth/breadth metadata mismatch for {key!r}: "
                f"{dmeta.get(key)!r} != {bmeta.get(key)!r}"
            )

    if dmeta.get("ablation_condition") != "depth":
        raise ValueError("First input is not marked as depth.")
    if bmeta.get("ablation_condition") != "breadth":
        raise ValueError("Second input is not marked as breadth.")

    def delta(key: str):
        left, right = bm.get(key), dm.get(key)
        if left is None or right is None:
            return None
        return left - right

    summary = {
        "ablation_family": "depth_vs_breadth",
        "dataset": dmeta.get("ablation_dataset"),
        "model": dmeta.get("model_metadata", {}).get("model_name"),
        "benchmark_version": dmeta.get("benchmark_version"),
        "benchmark_size": dmeta.get("benchmark_size"),
        "ablation_id": dmeta.get("ablation_id"),
        "total_output_token_budget": dmeta.get(
            "ablation_total_output_token_budget"
        ),
        "breadth_k": dmeta.get("ablation_breadth_k"),
        "per_sample_output_token_budget": dmeta.get(
            "ablation_per_sample_output_token_budget"
        ),
        "depth": {
            "accuracy": dm.get("accuracy"),
            "runtime_seconds": dm.get("runtime_seconds"),
            "total_input_tokens": dm.get("total_input_tokens"),
            "total_output_tokens": dm.get("total_output_tokens"),
        },
        "breadth": {
            "accuracy": bm.get("accuracy"),
            "runtime_seconds": bm.get("runtime_seconds"),
            "total_input_tokens": bm.get("total_input_tokens"),
            "total_output_tokens": bm.get("total_output_tokens"),
        },
        "breadth_minus_depth": {
            "accuracy": delta("accuracy"),
            "runtime_seconds": delta("runtime_seconds"),
            "total_input_tokens": delta("total_input_tokens"),
            "total_output_tokens": delta("total_output_tokens"),
        },
        "source_paths": {
            "depth": str(args.depth_dir),
            "breadth": str(args.breadth_dir),
        },
    }

    destination = args.output or (
        args.depth_dir.parent / "depth_vs_breadth_analysis.json"
    )
    with destination.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
