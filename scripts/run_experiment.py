#!/usr/bin/env python3
"""Run one experiment against an existing fixed benchmark manifest."""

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

from llm_reasoning_benchmark.benchmark import BenchmarkManager
from llm_reasoning_benchmark.config import ExperimentConfig
from llm_reasoning_benchmark.data.registry import DATASET_REGISTRY
from llm_reasoning_benchmark.evaluation import Evaluator
from llm_reasoning_benchmark.factories import ExperimentFactory
from llm_reasoning_benchmark.io import ResultSerializer
from llm_reasoning_benchmark.models import GenerationConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run one experiment using an existing fixed benchmark split."
        )
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--benchmark-dir", default="benchmark_splits")
    parser.add_argument(
        "--benchmark-subset",
        choices=(
            "full",
            "first_20",
            "second_20",
            "third_20",
            "final_20",
            "first_40",
            "second_40",
        ),
        default="full",
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument(
        "--inference",
        choices=("single", "self_consistency", "buffer_of_thought"),
        default="single",
    )
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config-file", default=None)
    parser.add_argument("--prompt-version", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.benchmark_subset == "full":
        split = BenchmarkManager.load(
            args.dataset,
            args.benchmark_dir,
        )
    else:
        subset_path = (
            Path(args.benchmark_dir)
            / "subsets"
            / f"{args.dataset}_{args.benchmark_subset}.json"
        )

        split = BenchmarkManager.load_path(
            subset_path,
        )

    dataset_cls = DATASET_REGISTRY[args.dataset]
    dataset = dataset_cls(split=split.split)
    questions = dataset.select(split.ids)

    if [question.id for question in questions] != split.ids:
        raise RuntimeError(
            "Dataset selection did not reproduce the benchmark IDs exactly."
        )

    generation = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        do_sample=args.do_sample,
        random_seed=args.random_seed,
        deterministic=args.deterministic,
        num_samples=args.num_samples,
        enable_thinking=args.enable_thinking
    )

    config = ExperimentConfig(
        questions=questions,
        model=args.model,
        prompting_strategy=args.method,
        inference_strategy=args.inference,
        generation=generation,
        config_file=args.config_file,
        prompt_version=args.prompt_version,
    )

    runner = ExperimentFactory.create(config)
    runner.metadata["benchmark_version"] = split.version

    experiment = runner.run()
    evaluation = Evaluator().evaluate(experiment)

    output_dir = Path(args.output_dir)
    ResultSerializer().save(
        experiment,
        evaluation,
        output_dir,
    )

    print("Experiment completed.")
    print(f"Experiment ID: {experiment.metadata.get('experiment_id')}")
    print(f"Dataset: {experiment.dataset}")
    print(f"Method: {experiment.prompting_strategy}")
    print(f"Inference: {experiment.inference_strategy}")
    print(f"Examples: {experiment.num_examples}")
    print(f"Accuracy: {evaluation.accuracy:.6f}")
    print(f"Output: {output_dir}")


if __name__ == "__main__":
    main()
