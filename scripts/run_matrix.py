#!/usr/bin/env python3
"""Launch explicitly selected cells from the machine-readable matrix."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from llm_reasoning_benchmark.config import load_experiment_matrix


DEFAULT_MATRIX = PROJECT_ROOT / "configs" / "experiment_matrix.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch selected cells from experiment_matrix.yaml."
    )
    parser.add_argument("--matrix", default=str(DEFAULT_MATRIX))
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--benchmark-dir", default="benchmark_splits")
    parser.add_argument("--benchmark-subset", default="full")
    parser.add_argument("--output-root", default="results")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--deterministic", action="store_true")
    return parser.parse_args()


def inference_for_method(method: str) -> str:
    if method == "self_consistency":
        return "self_consistency"
    if method == "buffer_of_thought":
        return "buffer_of_thought"
    return "single"


def main() -> None:
    args = parse_args()
    matrix = load_experiment_matrix(args.matrix)

    models = {
        model.id: model
        for model in matrix.models
    }
    datasets = {
        dataset.id: dataset
        for dataset in matrix.datasets
    }

    if args.model_id not in models:
        raise ValueError(
            f"Unknown model-id {args.model_id!r}. "
            f"Available: {sorted(models)}"
        )

    if args.method not in matrix.methods:
        raise ValueError(
            f"Unknown method {args.method!r}. "
            f"Available: {matrix.methods}"
        )

    if args.dataset not in datasets:
        raise ValueError(
            f"Unknown dataset {args.dataset!r}. "
            f"Available: {sorted(datasets)}"
        )

    model = models[args.model_id]
    dataset = datasets[args.dataset]

    if model.group == "primary" and model.selection_status == "candidate":
        raise RuntimeError(
            "This model is still marked as a candidate in the matrix. "
            "Do not launch it as an official condition until the final "
            "freeze milestone selects it explicitly."
        )

    inference = inference_for_method(args.method)

    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "run_experiment.py"),
        "--dataset",
        dataset.id,
        "--benchmark-dir",
        args.benchmark_dir,
        "--benchmark-subset",
        args.benchmark_subset,
        "--model",
        model.model,
        "--method",
        args.method,
        "--inference",
        inference,
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--temperature",
        str(args.temperature),
        "--top-p",
        str(args.top_p),
        "--random-seed",
        str(args.random_seed),
        "--output-dir",
        str(
            Path(args.output_root)
            / model.id
            / dataset.id
            / args.method
        ),
    ]

    if args.top_k is not None:
        command.extend(["--top-k", str(args.top_k)])

    if args.do_sample:
        command.append("--do-sample")

    if args.enable_thinking:
        command.append("--enable-thinking")

    if args.deterministic:
        command.append("--deterministic")

    if args.num_samples != 1:
        command.extend(
            ["--num-samples", str(args.num_samples)]
        )

    print("Executing:")
    print(" ".join(command))

    subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()
