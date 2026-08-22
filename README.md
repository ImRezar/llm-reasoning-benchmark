# LLM Reasoning Benchmark

Benchmarking inference-time reasoning strategies for large language models across fixed reasoning benchmarks under controlled inference budgets.

## Current project state

The repository is in the **pre-experiment development stage**. The machine-readable experiment matrix is intentionally marked `pre_freeze`; the final model revisions, prompt freeze, statistical protocol, and experiment matrix freeze are completed in a dedicated final-freeze milestone.

## Project layout

```text
configs/
  experiment_matrix.yaml       # current machine-readable experiment matrix
  reasoning_budget.yaml        # reasoning-budget sensitivity settings

docs/
  software_architecture.md    # live execution path and module responsibilities

scripts/
  build_benchmarks.py         # preparation: construct fixed benchmark manifests
  run_experiment.py           # execute one condition on a fixed benchmark
  run_matrix.py               # launch an explicitly selected matrix cell
  run_reasoning_budget_sensitivity.py
                              # execute max_new_tokens sensitivity analysis

benchmark_splits/              # generated fixed benchmark manifests
results/                       # generated experiment artifacts
logs/                          # generated reproducibility logs

src/llm_reasoning_benchmark/
  benchmark/                  # benchmark construction and persistence
  config/                     # experiment configuration/matrix
  data/                       # dataset adapters and registry
  evaluation/                 # correctness, metrics, evaluation
  experiments/                # execution + analysis utilities
  factories/                  # ExperimentFactory
  inference/                  # inference strategies
  io/                         # experiment artifact serialization
  logging/                    # reproducibility logging
  models/                     # model backends
  parsing/                    # answer parsing
  prompting/                 # reasoning prompts and BoT
  templates/                 # prompt template files
  utils/                     # environment/reproducibility utilities
```

## Environment

The project requires Python 3.11 or newer.

From the repository root:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Windows Command Prompt:

```cmd
.venv\Scripts\activate.bat
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

## Google Colab

Clone the private repository after authenticating with GitHub, then move into the repository:

```python
!git clone https://github.com/<YOUR_USERNAME>/<YOUR_PRIVATE_REPO>.git
%cd <YOUR_REPOSITORY>
```

Install dependencies:

```python
!pip install -r requirements.txt
!pip install -e .
```

Verify the package import:

```python
from llm_reasoning_benchmark.config import ExperimentConfig
from llm_reasoning_benchmark.data.registry import DATASET_REGISTRY
print(sorted(DATASET_REGISTRY))
```

For gated Hugging Face models, authenticate in the notebook before execution using the Hugging Face CLI/token mechanism appropriate to the environment.

## Benchmark preparation

Official experiments must consume a fixed benchmark manifest. Benchmark construction is a preparation step, not part of the official model comparison loop.

Build one dataset benchmark:

```bash
python scripts/build_benchmarks.py --dataset gsm8k --size 80 --seed 42
```

Build several:

```bash
python scripts/build_benchmarks.py \
  --dataset gsm8k gsm_plus math proofwriter strategyqa csqa2 commonsenseqa reclor logicqa2 \
  --size 80 \
  --seed 42
```

The resulting manifests are stored under:

```text
benchmark_splits/
```

Do not rebuild them during official experiment execution.

## Run one experiment

The official execution path uses an existing benchmark manifest.

Example:

```bash
python scripts/run_experiment.py \
  --dataset gsm8k \
  --model meta-llama/Llama-3.2-1B-Instruct \
  --method cot \
  --inference single \
  --max-new-tokens 512 \
  --temperature 0.0 \
  --top-p 1.0 \
  --random-seed 42 \
  --output-dir results/development/gsm8k/cot
```

The script verifies that the dataset selection reproduces the exact IDs stored in the benchmark manifest.

## Self-Consistency

Example with three samples:

```bash
python scripts/run_experiment.py \
  --dataset strategyqa \
  --model meta-llama/Llama-3.2-1B-Instruct \
  --method cot \
  --inference self_consistency \
  --max-new-tokens 256 \
  --temperature 0.7 \
  --top-p 1.0 \
  --do-sample \
  --num-samples 3 \
  --random-seed 42 \
  --output-dir results/development/strategyqa/self_consistency
```

The self-consistency configuration is intentionally explicit: sampling must be enabled and the number of samples must be greater than one.

## Matrix launch

The matrix file is:

```text
configs/experiment_matrix.yaml
```

It is currently marked `pre_freeze`. Candidate models are not launched automatically.

Example development-model cell:

```bash
python scripts/run_matrix.py \
  --model-id llama32_1b \
  --method cot \
  --dataset gsm8k \
  --benchmark-dir benchmark_splits \
  --output-root results/matrix
```

For candidate primary models, first complete the final model-selection/freeze milestone and change their matrix status accordingly.

## Reasoning-budget sensitivity

The sensitivity analysis varies `max_new_tokens` on the **same fixed benchmark** while holding the model, prompting strategy, seed, and other generation parameters constant. Transformers defines `max_new_tokens` as the maximum number of newly generated tokens, independent of prompt length. citeturn205761search0turn205761search1

Run a single-trajectory CoT sweep:

```bash
python scripts/run_reasoning_budget_sensitivity.py \
  --dataset gsm8k \
  --model meta-llama/Llama-3.2-1B-Instruct \
  --method cot \
  --inference single \
  --budgets 128 256 512 \
  --temperature 0.0 \
  --random-seed 42 \
  --output-dir results/budget_sensitivity/gsm8k/cot
```

For self-consistency, the budget is the per-sample `max_new_tokens` ceiling; total allocated generation therefore scales with K:

```bash
python scripts/run_reasoning_budget_sensitivity.py \
  --dataset gsm8k \
  --model meta-llama/Llama-3.2-1B-Instruct \
  --method cot \
  --inference self_consistency \
  --budgets 64 128 256 \
  --temperature 0.7 \
  --do-sample \
  --num-samples 3 \
  --random-seed 42 \
  --output-dir results/budget_sensitivity/gsm8k/self_consistency
```

This is an analysis utility, not a seventh primary reasoning strategy.

## Experiment outputs

Each run produces:

```text
experiment.json
evaluation.json
predictions.csv
traces.jsonl
```

Reproducibility metadata is written under:

```text
logs/<experiment_id>.json
```

The same experiment ID is associated with the run's output artifacts.

## Tests

From the repository root:

```bash
pytest -q
```

For targeted development checks:

```bash
pytest -q tests/test_transformers_backend.py
pytest -q tests/test_experiment_factory.py
pytest -q tests/test_self_consistency.py
pytest -q tests/test_traces.py
pytest -q tests/test_logging_reproducibility.py
```

## Official execution policy

1. Build and verify the benchmark manifests once.
2. Freeze the final experimental configuration in the dedicated freeze milestone.
3. Use `scripts/run_experiment.py`/`run_matrix.py` for official runs.
4. Do not manually edit benchmark IDs between model/method runs.
5. Preserve the generated JSON/CSV/JSONL/log artifacts for every run.
6. Keep development-model results separate from scientific conclusions.

See `docs/software_architecture.md` for the detailed live execution path.
