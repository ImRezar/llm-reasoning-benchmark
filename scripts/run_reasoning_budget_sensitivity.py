#!/usr/bin/env python3
"""Run a reasoning-budget sensitivity sweep on a fixed benchmark."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from llm_reasoning_benchmark.benchmark import BenchmarkManager
from llm_reasoning_benchmark.data.registry import DATASET_REGISTRY
from llm_reasoning_benchmark.experiments import (
    ReasoningBudgetSensitivityConfig,
    ReasoningBudgetSensitivityRunner,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sweep max_new_tokens on one fixed benchmark."
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--benchmark-dir", default="benchmark_splits")
    parser.add_argument("--model", required=True)
    parser.add_argument("--method", default="cot")
    parser.add_argument(
        "--inference",
        choices=("single", "self_consistency"),
        default="single",
    )
    parser.add_argument(
        "--budgets",
        type=int,
        nargs="+",
        required=True,
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    split = BenchmarkManager.load(
        args.dataset,
        args.benchmark_dir,
    )

    dataset_cls = DATASET_REGISTRY[args.dataset]
    dataset = dataset_cls(split=split.split)
    questions = dataset.select(split.ids)

    if [question.id for question in questions] != split.ids:
        raise RuntimeError(
            "Dataset selection did not reproduce the benchmark IDs exactly."
        )

    config = ReasoningBudgetSensitivityConfig(
        questions=questions,
        model=args.model,
        prompting_strategy=args.method,
        inference_strategy=args.inference,
        budgets=tuple(args.budgets),
        output_root=Path(args.output_dir),
        temperature=args.temperature,
        top_p=args.top_p,
        do_sample=args.do_sample,
        random_seed=args.random_seed,
        deterministic=args.deterministic,
        num_samples=args.num_samples,
    )

    runner = ReasoningBudgetSensitivityRunner(config)
    evaluations = runner.run()

    print("Reasoning-budget sensitivity completed.")
    for budget, evaluation in sorted(evaluations.items()):
        print(
            f"budget={budget} "
            f"accuracy={evaluation.accuracy:.6f} "
            f"runtime={evaluation.runtime_seconds:.4f}"
        )


if __name__ == "__main__":
    main()
