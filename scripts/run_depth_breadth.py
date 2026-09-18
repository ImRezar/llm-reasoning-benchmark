#!/usr/bin/env python3
"""Execute and persist the controlled depth-vs-breadth ablation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from llm_reasoning_benchmark.benchmark import BenchmarkManager
from llm_reasoning_benchmark.data.registry import DATASET_REGISTRY
from llm_reasoning_benchmark.evaluation import Evaluator
from llm_reasoning_benchmark.experiments.depth_breadth import (
    DepthBreadthAblationConfig,
    DepthBreadthAblationRunner,
)
from llm_reasoning_benchmark.io import ResultSerializer


SUBSETS = (
    "full",
    "first_20",
    "second_20",
    "third_20",
    "final_20",
    "first_40",
    "second_40",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the frozen depth-vs-breadth ablation on one fixed "
            "benchmark subset and persist both conditions."
        )
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--benchmark-dir", default="benchmark_splits")
    parser.add_argument("--benchmark-subset", choices=SUBSETS, default="full")
    parser.add_argument("--model", required=True)
    parser.add_argument("--total-output-token-budget", type=int, required=True)
    parser.add_argument("--breadth-k", type=int, required=True)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--output-root", default="results")
    return parser.parse_args()


def load_questions(args: argparse.Namespace):
    if args.benchmark_subset == "full":
        split = BenchmarkManager.load(args.dataset, args.benchmark_dir)
    else:
        split_path = (
            Path(args.benchmark_dir)
            / "subsets"
            / f"{args.dataset}_{args.benchmark_subset}.json"
        )
        split = BenchmarkManager.load_path(split_path)

    dataset = DATASET_REGISTRY[args.dataset](split=split.split)
    questions = dataset.select(split.ids)

    if [question.id for question in questions] != split.ids:
        raise RuntimeError(
            "Dataset selection did not reproduce the frozen benchmark IDs exactly."
        )

    return split, questions


def main() -> None:
    args = parse_args()
    split, questions = load_questions(args)

    config = DepthBreadthAblationConfig(
        model=args.model,
        questions=questions,
        total_output_token_budget=args.total_output_token_budget,
        breadth_k=args.breadth_k,
        temperature=args.temperature,
        top_p=args.top_p,
        random_seed=args.random_seed,
        deterministic=args.deterministic,
    )

    runner = DepthBreadthAblationRunner(config)
    depth, breadth = runner.run()

    # Attach the fixed benchmark identity after execution. The ablation
    # runner already validates that both conditions used the same IDs.
    for result, condition in ((depth, "depth"), (breadth, "breadth")):
        result.metadata["benchmark_version"] = split.version
        result.metadata["benchmark_subset"] = args.benchmark_subset
        result.metadata["benchmark_question_ids"] = list(split.ids)
        result.metadata["ablation_dataset"] = args.dataset
        result.metadata["ablation_condition"] = condition

    evaluator = Evaluator()
    depth_eval = evaluator.evaluate(depth)
    breadth_eval = evaluator.evaluate(breadth)

    output_base = (
        Path(args.output_root)
        / args.model.replace("/", "__")
        / args.dataset
        / "depth_vs_breadth"
        / f"budget_{args.total_output_token_budget}_k_{args.breadth_k}"
    )

    serializer = ResultSerializer()
    serializer.save(depth, depth_eval, output_base / "depth")
    serializer.save(breadth, breadth_eval, output_base / "breadth")

    summary = {
        "ablation_family": "depth_vs_breadth",
        "dataset": args.dataset,
        "benchmark_subset": args.benchmark_subset,
        "benchmark_version": split.version,
        "model": args.model,
        "total_output_token_budget": args.total_output_token_budget,
        "breadth_k": args.breadth_k,
        "per_sample_output_token_budget": (
            args.total_output_token_budget // args.breadth_k
        ),
        "temperature": args.temperature,
        "top_p": args.top_p,
        "random_seed": args.random_seed,
        "conditions": {
            "depth": {
                "accuracy": depth_eval.accuracy,
                "runtime_seconds": depth_eval.runtime_seconds,
                "total_input_tokens": depth_eval.total_input_tokens,
                "total_output_tokens": depth_eval.total_output_tokens,
            },
            "breadth": {
                "accuracy": breadth_eval.accuracy,
                "runtime_seconds": breadth_eval.runtime_seconds,
                "total_input_tokens": breadth_eval.total_input_tokens,
                "total_output_tokens": breadth_eval.total_output_tokens,
            },
        },
        "output_paths": {
            "depth": str(output_base / "depth"),
            "breadth": str(output_base / "breadth"),
        },
    }

    with (output_base / "ablation_summary.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    print("Depth-vs-breadth ablation completed.")
    print(f"Depth output:   {output_base / 'depth'}")
    print(f"Breadth output: {output_base / 'breadth'}")
    print(f"Summary:        {output_base / 'ablation_summary.json'}")


if __name__ == "__main__":
    main()
