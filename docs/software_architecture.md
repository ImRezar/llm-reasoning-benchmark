# Software Architecture

## Purpose

The repository implements an inference-time reasoning benchmark. The live execution path is deliberately separated into benchmark construction, experiment execution, inference/model backends, evaluation, and artifact serialization.

## Live Execution Path

```text
Fixed benchmark manifest
        |
        v
BenchmarkManager.load()
        |
        v
dataset.load() -> dataset.select(split.ids)
        |
        v
ExperimentConfig(questions=...)
        |
        v
ExperimentFactory.create()
        |
        +--> TransformersModel
        |
        +--> PromptRegistry
        |
        +--> InferenceRegistry
                |
                +--> single
                +--> self_consistency
                +--> buffer_of_thought
        |
        v
ExperimentRunner.run()
        |
        v
ExperimentResult
        |
        +--> Evaluator
        |      +--> accuracy
        |      +--> exact match
        |      +--> F1
        |      +--> latency
        |      +--> token metrics
        |      +--> accuracy per second
        |      +--> output tokens per correct answer
        |      +--> pass@k
        |      +--> RROC (macro-analysis layer)
        |
        +--> ResultSerializer
        |      +--> experiment.json
        |      +--> evaluation.json
        |      +--> predictions.csv
        |      +--> traces.jsonl
        |
        +--> Reproducibility logging
               +--> logs/<experiment_id>.json
```

## Benchmark Layer

`src/llm_reasoning_benchmark/benchmark/` owns fixed benchmark construction and persistence.

Official experiment scripts **load** an existing `BenchmarkSplit`; they do not rebuild a benchmark during an experiment.

The important objects are:

- `BenchmarkBuilder` — constructs a benchmark during the preparation stage.
- `BenchmarkManager` — persists/loads a benchmark manifest.
- `BenchmarkSplit` — stores dataset, split, version, IDs, and selection metadata.
- `difficulty.py` — calculates dataset-specific difficulty observations and selection.

## Dataset Layer

`src/llm_reasoning_benchmark/data/` contains the nine dataset adapters and the registry.

Every loader converts its source data into the canonical `Question` representation.

The live experiment receives questions only through:

```python
benchmark = BenchmarkManager.load(...)
questions = dataset.select(benchmark.ids)
```

## Prompting Layer

`src/llm_reasoning_benchmark/prompting/` contains the six primary prompting/reasoning strategies:

- Direct
- Chain-of-Thought
- Chain-of-Draft
- Plan-and-Solve
- Self-Consistency
- Buffer-of-Thought

Prompt provenance is computed dynamically by hashing the prompt assets used by a run. This identifies the actual prompt state without freezing the prompt collection at this stage.

## Inference Layer

`src/llm_reasoning_benchmark/inference/` contains the strategy-specific execution logic.

`single.py` executes one generation.

`self_consistency.py` generates multiple sampled candidates and performs answer voting.

`bot_runner.py` executes the Buffer-of-Thought workflow.

## Model Layer

`src/llm_reasoning_benchmark/models/` contains the backend abstraction and Transformers backend.

The Transformers backend is responsible for:

- loading model/tokenizer revisions;
- generation;
- token accounting;
- generated-text extraction;
- parsing;
- model/runtime metadata.

## Evaluation Layer

`src/llm_reasoning_benchmark/evaluation/` contains correctness comparison and all current metrics.

`answer_matching.py` is the canonical correctness layer. Other metrics should consume that correctness definition rather than independently comparing gold/predicted values.

RROC is a macro-analysis metric. Its implementation must ensure that any baseline/method pair being compared refers to the appropriate benchmark context, while still allowing RROC to be reported across different models and datasets as separate analyses.

## Analysis Utilities

`src/llm_reasoning_benchmark/experiments/reasoning_budget.py` provides reasoning-budget sensitivity analysis.

This is an analysis layer and does not introduce a new primary reasoning method.

The depth-vs-breadth ablation is likewise an analysis utility and is not registered as a seventh primary method.

## Configuration

`configs/experiment_matrix.yaml` is the machine-readable matrix definition.

`configs/reasoning_budget.yaml` defines the currently planned sensitivity-analysis budgets.

The matrix remains `pre_freeze` until the final freeze milestone.

## Official Launch Scripts

The production launch path is:

```text
scripts/build_benchmarks.py
scripts/run_experiment.py
scripts/run_matrix.py
scripts/run_reasoning_budget_sensitivity.py
```

`build_benchmarks.py` is preparation-only.

`run_experiment.py` loads a pre-existing benchmark manifest and executes exactly one condition.

`run_matrix.py` resolves a selected model/method/dataset cell from the machine-readable matrix and delegates execution to `run_experiment.py`.

`run_reasoning_budget_sensitivity.py` executes a controlled budget sweep over one fixed benchmark.

## Deprecated Modules

The following modules remain temporarily for backward compatibility but are not part of the official execution path:

- `config/loader.py` — legacy YAML loader.
- `benchmark/split.py` — legacy benchmark representation.
- `benchmark/io.py` — legacy benchmark I/O.
- `models/factory.py` — legacy model factory.

The official path should use `ExperimentFactory`, `BenchmarkManager`, and the machine-readable experiment configuration.
