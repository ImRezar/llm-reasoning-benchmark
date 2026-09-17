# LLM Reasoning Benchmark

Benchmarking inference-time reasoning strategies for large language models across fixed reasoning benchmarks under controlled inference budgets.

## Current project state

The repository is entering the **full experiment phase**. The experimental pipeline and benchmark infrastructure are frozen for official runs. Development-model runs remain development artifacts and are not used as scientific conclusions.

## Project layout

```text
configs/
  experiment_matrix.yaml       # machine-readable experiment matrix
  reasoning_budget.yaml        # reasoning-budget sensitivity settings

docs/
  software_architecture.md    # live execution path and module responsibilities

scripts/
  build_benchmarks.py         # preparation: construct fixed benchmark manifests
  freeze_pipeline.py          # final pre-experiment freeze verification
  run_experiment.py           # execute one condition on a fixed benchmark
  run_matrix.py               # launch an explicitly selected matrix cell
  run_reasoning_budget_sensitivity.py
                              # execute max_new_tokens sensitivity analysis

benchmark_splits/              # frozen benchmark manifests and deterministic subsets
results/                       # generated official and development experiment artifacts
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
  parsing/                   # answer parsing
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

## Frozen benchmark

Official experiments consume the fixed benchmark manifests under:

```text
benchmark_splits/
```

The benchmark IDs and deterministic subsets must not be rebuilt or manually changed during official execution.

Each official run must use the same persisted question identities for the corresponding benchmark condition. The execution path verifies that dataset selection reproduces the IDs stored in the selected benchmark manifest.

## Final pipeline freeze

The final pipeline freeze is verified with:

```bash
python scripts/freeze_pipeline.py
```

The freeze verifier checks the repository state, required files, tests, and benchmark manifests and writes a machine-readable `FREEZE_MANIFEST.json`.

The verified repository state is then committed and identified by an annotated Git tag. After the final freeze, changes are restricted to genuine implementation or reproducibility corrections and must be documented in `DECISION_AND_AMENDMENT_LOG.md`.

## Run one official experiment

The official execution path uses an existing frozen benchmark manifest.

Example:

```bash
python scripts/run_experiment.py \
  --dataset gsm8k \
  --benchmark-dir benchmark_splits \
  --benchmark-subset first_20 \
  --model meta-llama/Llama-3.2-1B-Instruct \
  --method cot \
  --inference single \
  --max-new-tokens 512 \
  --temperature 0.0 \
  --top-p 1.0 \
  --random-seed 42 \
  --output-dir results/gsm8k/cot/first_20
```

For final scientific experiments, use the frozen primary model configurations rather than the development model shown in this example.

## Qwen-3 reasoning configuration

When the frozen experimental configuration specifies Qwen-3 reasoning mode, enable it explicitly and use the frozen sampling parameters:

```bash
python scripts/run_experiment.py \
  --dataset strategyqa \
  --benchmark-dir benchmark_splits \
  --benchmark-subset third_20 \
  --model Qwen/Qwen3-14B \
  --method buffer_of_thought \
  --inference buffer_of_thought \
  --max-new-tokens 512 \
  --temperature 0.6 \
  --top-p 0.95 \
  --top-k 20 \
  --do-sample \
  --enable-thinking \
  --random-seed 42 \
  --output-dir results/strategyqa/buffer_of_thought/third_20
```

The `--do-sample` and `--enable-thinking` options are boolean flags. Their presence enables the corresponding setting; `True` should not be written after the flag.

## Self-Consistency

Self-Consistency requires multiple independent sampled generations and aggregation across those generations.

Example with three samples:

```bash
python scripts/run_experiment.py \
  --dataset strategyqa \
  --benchmark-dir benchmark_splits \
  --benchmark-subset first_20 \
  --model meta-llama/Llama-3.2-1B-Instruct \
  --method cot \
  --inference self_consistency \
  --max-new-tokens 256 \
  --temperature 0.7 \
  --top-p 1.0 \
  --do-sample \
  --num-samples 3 \
  --random-seed 42 \
  --output-dir results/strategyqa/self_consistency/first_20
```

`--do-sample` alone does not create multiple generations. The number of generations is controlled separately by `--num-samples` for Self-Consistency.

## Matrix launch

The matrix launcher is:

```text
scripts/run_matrix.py
```

It delegates execution to `run_experiment.py` while preserving the selected model, method, dataset, benchmark subset, and generation configuration. It distinguishes the `single`, `self_consistency`, and `buffer_of_thought` inference paths.

Example:

```bash
python scripts/run_matrix.py \
  --model-id <MODEL_ID> \
  --method cot \
  --dataset gsm8k \
  --benchmark-dir benchmark_splits \
  --benchmark-subset first_20 \
  --output-root results \
  --max-new-tokens 512 \
  --temperature 0.0 \
  --top-p 1.0 \
  --random-seed 42
```

For Qwen-3 configurations, `--top-k`, `--do-sample`, and `--enable-thinking` can be supplied explicitly.

## Reasoning-budget sensitivity

The sensitivity analysis varies `max_new_tokens` on the same fixed benchmark while holding the model, prompting strategy, seed, and other generation parameters constant. This is an analysis utility, not an additional primary reasoning strategy.

## Experiment outputs

Each completed run produces:

```text
experiment.json
evaluation.json
predictions.csv
traces.jsonl
```

Reproducibility metadata is also written under:

```text
logs/<experiment_id>.json
```

The same experiment ID is associated with the run's output artifacts.

### Result-storage policy

All development and official experiment artifacts are stored under the single repository-level `results/` directory. Development results must remain distinguishable from official experiment results by their output paths and must never be used as scientific results.

Official runs should use a stable human-readable hierarchy such as:

```text
results/
  <model-id>/
    <dataset>/
      <method>/
        <benchmark-subset>/
          experiment.json
          evaluation.json
          predictions.csv
          traces.jsonl
```

The exact directory naming may follow the experiment launcher, but each completed run must have a unique, non-overwritten output location. Existing result artifacts must never be silently overwritten.

Do **not** create a Git commit after every individual inference run solely to preserve result files. Complete experiment artifacts should be preserved locally, backed up/downloaded from the execution environment, reviewed for validity, and then committed to the repository in coherent batches. The Git history should capture meaningful experimental milestones rather than every individual model inference.

If an execution fails or is interrupted, preserve its artifacts and record its status rather than overwriting the directory with a retry.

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
2. Complete and verify the final pipeline freeze before the first full-scale run.
3. Use the frozen pipeline for official runs.
4. Do not manually edit benchmark IDs between model/method runs.
5. Preserve the generated JSON/CSV/JSONL/log artifacts for every run.
6. Never silently overwrite an existing experiment result directory.
7. Keep development-model results separate from scientific conclusions.
8. Do not alter frozen experimental parameters based on observed full-experiment results.
9. Document any genuine post-freeze implementation correction in `DECISION_AND_AMENDMENT_LOG.md`.

See `docs/software_architecture.md` for the detailed live execution path.
