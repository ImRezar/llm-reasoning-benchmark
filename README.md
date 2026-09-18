# LLM Reasoning Benchmark

Benchmarking inference-time reasoning strategies for large language models across fixed reasoning benchmarks under controlled inference budgets.

## Project status

The repository is in the **final pre-experiment verification phase**. The benchmark manifests, inference pipeline, prompting, evaluation, logging, and analysis infrastructure are being prepared for the final experimental freeze.

Development-model runs are pipeline-validation artifacts and must not be treated as scientific results.

## Project layout

```text
benchmark_splits/              # frozen benchmark manifests and deterministic subsets
configs/                       # experiment configuration files
docs/                          # architecture and project documentation
scripts/
  build_benchmarks.py          # benchmark preparation
  build_benchmark_subsets.py  # deterministic subset construction
  verify_benchmark.py          # benchmark integrity checks
  verify_benchmark_subsets.py  # subset integrity checks
  freeze_pipeline.py           # final freeze verification
  run_experiment.py            # execute one experiment condition
  run_matrix.py                # launch selected matrix conditions
  run_depth_breadth.py         # depth-vs-breadth ablation
  analyze_depth_breadth.py     # depth-vs-breadth analysis
  run_reasoning_budget_sensitivity.py

src/llm_reasoning_benchmark/
  benchmark/                   # benchmark construction and persistence
  config/                      # experiment configuration
  data/                        # dataset adapters and registry
  evaluation/                 # correctness and metrics
  experiments/                 # experiment runners and analyses
  factories/                  # experiment construction
  inference/                  # inference strategies
  io/                          # artifact serialization
  logging/                     # reproducibility logging
  models/                      # model backends
  parsing/                    # answer parsing
  prompting/                  # prompts and Buffer-of-Thoughts
  templates/                  # prompt templates
  utils/                       # reproducibility utilities

results/                       # official and development experiment artifacts
logs/                          # reproducibility logs
paper/                         # manuscript materials
```

## Environment

Python 3.11 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

## Frozen benchmark

Official experiments use the fixed manifests under `benchmark_splits/`.

The repository contains nine benchmark datasets with 80 frozen question IDs per dataset, together with deterministic subsets. Official execution verifies both benchmark membership and question ordering.

Benchmark membership must not be rebuilt or manually changed during official execution.

## Reasoning strategies

The operational inference strategies are:

- Direct Answer
- Chain-of-Thought
- Chain-of-Draft
- Plan-and-Solve
- Self-Consistency
- Buffer-of-Thoughts

Self-Consistency requires multiple independently sampled generations followed by aggregation. `do_sample=True` by itself is not Self-Consistency.

## Generation configuration

The execution interface explicitly controls:

- `max_new_tokens`
- `temperature`
- `top_p`
- `top_k`
- `do_sample`
- `num_samples`
- `random_seed`
- deterministic execution
- model-native reasoning-mode flags where supported

For the frozen Qwen-3 reasoning configuration:

```text
enable_thinking = True
do_sample       = True
temperature     = 0.6
top_p           = 0.95
top_k           = 20
num_samples     = 1
```

## Run one experiment

```bash
python scripts/run_experiment.py \
  --dataset gsm8k \
  --benchmark-dir benchmark_splits \
  --benchmark-subset first_20 \
  --model <MODEL_ID> \
  --method cot \
  --inference single \
  --max-new-tokens 512 \
  --temperature 0.0 \
  --top-p 1.0 \
  --random-seed 42 \
  --output-dir results/<MODEL_ID>/gsm8k/cot/first_20
```

Use the frozen primary model configurations for official experiments.

## Self-Consistency

Example:

```bash
python scripts/run_experiment.py \
  --dataset strategyqa \
  --benchmark-dir benchmark_splits \
  --benchmark-subset first_20 \
  --model <MODEL_ID> \
  --method cot \
  --inference self_consistency \
  --max-new-tokens 256 \
  --temperature 0.7 \
  --top-p 1.0 \
  --do-sample \
  --num-samples 3 \
  --random-seed 42 \
  --output-dir results/<MODEL_ID>/strategyqa/self_consistency/first_20
```

## Matrix execution

`scripts/run_matrix.py` delegates selected matrix conditions to `run_experiment.py` while preserving the model, dataset, method, benchmark subset, and generation configuration.

```bash
python scripts/run_matrix.py \
  --model-id <MODEL_ID> \
  --method cot \
  --dataset gsm8k \
  --benchmark-dir benchmark_splits \
  --benchmark-subset first_20 \
  --output-root results
```

## Depth versus breadth

Depth-versus-breadth is a controlled ablation, not an additional primary reasoning strategy.

- **Depth:** one CoT trajectory using the full allocated output-token budget.
- **Breadth:** K independent CoT trajectories, each allocated `B/K` output tokens, followed by aggregation.

The ablation matches the **allocated output-token budget**, not total realized compute. Inference-call count, input tokens, latency, and other costs are measured separately.

```bash
python scripts/run_depth_breadth.py \
  --dataset gsm8k \
  --benchmark-dir benchmark_splits \
  --benchmark-subset first_20 \
  --model <MODEL_ID> \
  --total-output-token-budget 512 \
  --breadth-k 4 \
  --output-root results
```

## Reasoning-budget sensitivity

`scripts/run_reasoning_budget_sensitivity.py` evaluates the same fixed benchmark under different `max_new_tokens` budgets while keeping the other configured factors constant. It is an analysis utility, not an additional reasoning strategy.

## Evaluation and compute accounting

The evaluation layer uses dataset-aware correctness definitions and records the applicable performance and efficiency metrics, including accuracy, exact match/F1 where applicable, latency, input/output/total tokens, and derived efficiency measures.

RROC is a **cross-experiment macro-analysis metric**. It is not an inference-time strategy and is not computed independently from an isolated run.

Compute accounting includes all actual inference stages. Buffer-of-Thoughts accounting includes its auxiliary stages and initialization overhead where applicable. Self-Consistency retains the aggregate cost of its sampled generations.

## Experiment outputs

Each completed run produces:

```text
experiment.json
evaluation.json
predictions.csv
traces.jsonl
```

Reproducibility logs are stored under:

```text
logs/<experiment_id>.json
```

Results are stored under the repository-level `results/` directory. Existing experiment directories must never be silently overwritten.

## Final pipeline freeze

Run the verification gate from the repository root:

```bash
python scripts/freeze_pipeline.py
```

After verification passes, inspect and commit `FREEZE_MANIFEST.json`, then create the annotated freeze tag:

```bash
git add FREEZE_MANIFEST.json
git commit -m "Final experimental pipeline freeze"
git tag -a experiment-freeze-v1.0 -m "Final experimental pipeline freeze before full-scale experiments"
git push origin main
git push origin experiment-freeze-v1.0
```

Post-freeze implementation or reproducibility corrections must be documented in `DECISION_AND_AMENDMENT_LOG.md` and must preserve the frozen scientific design.

## Verification

```bash
pytest -q
python scripts/verify_benchmark.py
python scripts/verify_benchmark_subsets.py
```

See `docs/software_architecture.md` for the detailed execution path and module responsibilities.
