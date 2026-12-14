# Step 02 — Validation and Canonicalization

**Location:** `results/02_validate/`  
**Project:** LLM Reasoning Benchmark  
**Purpose:** Validate the raw scientific experiment archive and produce traceable, analysis-ready representations without modifying the original experimental evidence.

## 1. Purpose and scope

Step 02 establishes whether the experiment artifacts in `results/01_raw/scientific/` are sufficiently complete, internally consistent, and traceable to the frozen experimental design to support subsequent analysis.

It has four connected responsibilities:

1. **Inventory actual artifacts.** Discover experiment artifact bundles and record their paths, UUIDs, and observed metadata in an experiment registry.
2. **Validate against the frozen design.** Check artifact integrity, experiment identity, benchmark membership, question-level alignment, evaluation consistency, computational accounting, and applicable strategy-specific records.
3. **Reconcile and canonicalize evidence.** Preserve reported values, derive values only under explicit reconciliation rules, and create normalized experiment-, question-, and computation-level tables.
4. **Report validation evidence.** Record the outcome of each expected experimental condition, explain discrepancies, and state what is or is not ready for downstream analysis.

This stage is a data-integrity and evidence-preparation stage. It does **not** perform the study's descriptive, inferential, or qualitative research analysis; produce paper findings; or calculate cross-experiment RROC. Those activities belong to Step 03 and later stages under the frozen analysis protocol.

The governing research questions, experimental factors, strategy definitions, benchmark membership, model configurations, prompts, and evaluation methodology remain those established by the Formal Research Protocol, Experimental Specification, and recorded project decisions. This README describes the organization and intended use of Step 02 outputs; detailed validation criteria and metric formulas are defined in the accompanying YAML files.

## 2. Inputs and evidence hierarchy

### Primary inputs

- `results/01_raw/scientific/` — original scientific experiment artifacts.
- `results/RESULTS_MANIFEST.yaml` — raw-archive inventory, artifact-role descriptions, and provenance guidance.
- `benchmark_splits/` — frozen benchmark manifests and question identities used to verify benchmark membership.
- The governing Formal Research Protocol, Experimental Specification, and applicable decision/amendment records.

### Raw artifact roles

The observed archive uses the following artifact roles. The actual path and filename discovered for each experiment must be retained in the registry; filenames must not be silently normalized in the raw archive.

| Artifact role | Observed artifact | Purpose |
|---|---|---|
| Execution provenance | UUID-named JSON file | Run identity, model/tokenizer and prompt provenance, generation configuration, benchmark identity, runtime, and execution metadata where recorded |
| Experiment record | `experiment.json` | Structured experiment configuration and run metadata |
| Evaluation record | `evaluation.json` | Reported experiment-level performance and computational metrics |
| Predictions | `predictions.csv` | Question-level answers, correctness, and recorded question-level measurements |
| Reasoning/execution traces | Usually `traces.jsonl` | Question-level trace and execution records; actual filename and record location are preserved |

The UUID recorded in the experiment artifacts is the experiment identifier. The UUID-named provenance file is not to be renamed or described as `logs.json` unless a separate, traceable repository change establishes that convention.

### Evidence hierarchy

Validation decisions follow this order:

1. Formal Research Protocol.
2. Experimental Specification.
3. Explicit project decisions and amendments.
4. Frozen implementation and configuration.
5. Executed raw artifacts and provenance.
6. Validated canonical representations.

A discrepancy between intended methodology and observed execution must be recorded and investigated. Implementation behavior or a directory name does not silently override a governing specification. Missing evidence is `UNVERIFIED`, not assumed to be valid.

## 3. Expected conditions and actual artifact registry

The frozen primary matrix contains **3 evaluation models × 9 datasets × 6 reasoning strategies = 162 expected conditions**.

Two different records are therefore maintained for two different purposes:

- **`experiment_registry.csv` is an inventory of actual candidate artifact bundles found in the raw archive.** It records what exists, where it exists, and what its artifacts report. It does not create placeholder experiments for absent conditions.
- **`validation_report.json` is organized around the 162 expected matrix conditions.** It contains exactly one record for each expected condition, whether or not a corresponding valid artifact bundle is found.

An expected condition with no matching artifact bundle remains in the report with no fabricated UUID and a failed presence check. An actual candidate whose directory path conflicts with its internal metadata remains in the registry and is reported as a discrepancy. It must not be silently discarded, relabeled, or counted as satisfying a different expected condition without evidence.

In particular, candidate bundles in nested or unexpected directories are included in the registry. The path-derived model/domain/dataset/method and the metadata-derived prompting/inference strategy are recorded separately so that path-versus-metadata discrepancies remain visible. Registry inclusion alone does not establish that a candidate is a canonical scientific experiment.

The registry and report are complementary, not duplicate inventories:

| Artifact | Unit represented | Main question answered |
|---|---|---|
| `experiment_registry.csv` | Actual discovered candidate artifact bundle | What experiment-like artifact sets are present in the archive? |
| `validation_report.json` | Expected matrix condition | Is there a corresponding artifact set, and does it pass the applicable validation checks? |

## 4. Directory structure and output roles

```text
results/
├── RESULTS_MANIFEST.yaml
├── 01_raw/
│   └── scientific/
│       └── ...                         # Original experiment artifacts; preserved
└── 02_validate/
    ├── README.md
    ├── validation_checks.yaml
    ├── metric_reconciliation_rules.yaml
    ├── validation_summary.md
    ├── validation_report.json
    ├── 01_experiment_registry/
    │   └── experiment_registry.csv
    ├── 02_canonical_data/
    │   ├── experiment_metrics.csv
    │   ├── question_results.csv
    │   ├── computation_events.csv
    │   └── data_dictionary.yaml
    ├── 03_strategy_diagnostics/
    │   ├── self_consistency_samples.csv
    │   ├── self_consistency_diagnostics.csv
    │   ├── bot_question_diagnostics.csv
    │   └── bot_template_usage.csv
    ├── 04_paired_analysis_data/
    │   └── paired_condition_comparisons.csv
    └── 05_trace_index/
        └── trace_index.csv
```

### Root-level documentation and reports

- **`README.md`** — explains the stage, its inputs, output architecture, workflow, and boundaries.
- **`validation_checks.yaml`** — defines the expected matrix, validation checks, evidence requirements, criteria, and procedures. It is the machine-readable validation specification.
- **`metric_reconciliation_rules.yaml`** — defines metric source priority, formulas, aggregation rules, and the distinction between reported, recomputed, and derived values.
- **`validation_summary.md`** — presents the consolidated validation outcome, material discrepancies, limitations, and readiness assessment in human-readable form.
- **`validation_report.json`** — contains the structured condition-level validation results: exactly 162 expected-condition records, with nested check outcomes and findings.

### Experiment registry

`01_experiment_registry/experiment_registry.csv` indexes actual candidate bundles discovered in the raw archive. It records, where available:

- experiment UUID and raw artifact paths;
- path-derived model, reasoning domain, dataset, and method;
- metadata-derived model, prompting strategy, and inference strategy;
- model and tokenizer identifiers/revisions;
- prompt version or hash;
- generation configuration and benchmark identity;
- provenance and artifact-presence references;
- anomaly indicators, including path-versus-metadata discrepancies.

Unknown values remain empty/unknown according to the data dictionary. They are not inferred from directory names when the artifact metadata is authoritative for the run.

### Canonical data

`02_canonical_data/` contains normalized records derived from the raw artifacts:

- **`experiment_metrics.csv`** — one row per experiment admitted as canonical by validation, including reported, recomputed, and derived experiment-level metrics and aggregate computational measurements.
- **`question_results.csv`** — one row per experiment-question pair, retaining question identity, gold and predicted answers, correctness, question-level cost, parsing/truncation observations, prompt provenance, trace reference, and available benchmark metadata.
- **`computation_events.csv`** — one row per observed computational event or stage. It represents ordinary generations, individual Self-Consistency samples, Buffer-of-Thoughts stages, and initialization where recorded. Question/sample identifiers are optional for experiment-scoped events. LLM inference events are distinguished from retrieval or other non-LLM events.
- **`data_dictionary.yaml`** — defines field names, types, units, source artifacts, derivation, observed-versus-derived status, and null semantics.

Candidate bundles that have unresolved identity or condition-mapping discrepancies remain visible in the registry and validation findings. They are not silently promoted into canonical experiment metrics.

### Strategy diagnostics

`03_strategy_diagnostics/` preserves strategy-specific evidence that cannot be represented adequately by a single aggregate metric row:

- **`self_consistency_samples.csv`** — one row per generated sample, including sample index, answer, correctness, and per-sample computational measurements where recorded.
- **`self_consistency_diagnostics.csv`** — one row per Self-Consistency question, including sample-level pass@k for supported values of k, sample accuracy, majority-vote correctness, agreement, entropy, vote margin, answer diversity, and sample-cost summaries. Pass@k is reconstructed from per-sample correctness using the frozen reconciliation rule; a reported aggregate in `evaluation.json` is not copied as the recomputed value.
- **`bot_question_diagnostics.csv`** — one row per Buffer-of-Thoughts question, retaining applicable retrieval similarity/mode, selected template, fallback behavior, stage costs, and outcome.
- **`bot_template_usage.csv`** — template-level usage, outcomes, similarity, and cost summaries, with a stable template identity derived from template content. These are observational summaries and do not establish causal template effects.

### Paired analysis data

`04_paired_analysis_data/paired_condition_comparisons.csv` contains question-level matched comparisons for conditions that share the same model/dataset context or strategy/dataset context, as applicable. Pairing uses exact matching `question_id` values. It retains correctness-pair categories, answer agreement, and token/latency differences. It is an input to Step 03, not a statistical-results table; statistical procedures remain governed by the frozen statistical protocol.

### Trace index

`05_trace_index/trace_index.csv` indexes raw trace records by experiment, question, source path, and record/line location. It includes relevant answer, correctness, prompt, truncation, parsing, and trace-availability fields where present. It does not duplicate full trace content. A final response and a separate reasoning-trace field remain distinct when the source artifact distinguishes them.

## 5. Cross-dataset analytical preservation

Canonical extraction must preserve the agreed analytical opportunities **across all models, datasets, and strategies**, rather than limiting them to a selected method or benchmark. The following dimensions are part of the extraction and data-dictionary requirements. They do not require separate output files for each dimension.

| Analytical dimension | Data to preserve or derive | Potential analysis |
|---|---|---|
| Output-length distribution | Mean, median, dispersion, quantiles, per-question output tokens | Reasoning length versus performance and efficiency |
| Input/output cost share | Input tokens, output tokens, total tokens, their proportions | Whether methods spend more computation on input processing or generation |
| Correct-versus-incorrect cost | Tokens and latency grouped by outcome | Whether incorrect answers consume more or less computation |
| Truncation behavior | Truncation flags, output lengths, answer availability | Relationship between truncation and failures |
| Answer extraction behavior | Empty answers, parsed answers, correctness | Distinguishing parsing failures from incorrect reasoning outcomes |
| Cross-strategy disagreement | Paired answers and correctness | Whether strategies solve different subsets of questions |
| Cross-model disagreement | Paired answers and correctness | Model-specific strengths and shared failure patterns |
| Prompt footprint | Prompt versions, input tokens, raw prompt length | Differences in prompt overhead and total computational requirements |
| Difficulty-conditioned behavior | Frozen benchmark question observations | Performance and cost across available dataset-specific difficulty characteristics |
| Computational throughput | Output tokens and measured latency | Observed generation throughput across conditions |
| Trace structure | Response length, word count, available structural markers | Descriptive comparison of generated reasoning outputs |
| Strategy-specific computation | Individual sample and stage-level events | Where additional computation is spent and how it relates to outcomes |

The following qualifications apply throughout extraction and reporting:

- **Input-token share** can be calculated directly from recorded input and total token counts when both are available and use compatible accounting. It must not be confused with the exact token cost attributable only to the strategy prompt.
- **Prompt-only token overhead** requires the corresponding tokenizer and chat-template behavior. A character-count or word-count estimate must not be labeled as an exact prompt-token cost. Raw prompt length and prompt version/hash may still be retained as descriptive provenance when available.
- **Difficulty information** is dataset-specific. Preserve the frozen benchmark's available difficulty observations or proxies, but do not treat them as one standardized difficulty scale across datasets. Missing difficulty metadata is not a reason to invent a value.
- **Throughput** is reported as observed output-token throughput using the recorded output-token count and measured latency, with its exact denominator and latency semantics stated. It is not an intrinsic model-generation speed unless the latency measurement is known to isolate generation time.
- **Trace structure** measures observable response characteristics. Length, word count, sentence count, or structural markers are descriptive features and are not direct measures of reasoning quality.
- **Strategy-specific computation** must include every recorded inference stage and sample. Self-Consistency cost cannot be represented by one sampled trajectory alone; Buffer-of-Thoughts cost cannot be represented by final reasoning alone when auxiliary stages or initialization costs are recorded.
- **Outcome-conditioned cost** and disagreement summaries are descriptive evidence. They do not, by themselves, establish causal mechanisms.
- A single experiment execution does not establish run-to-run variance. Self-Consistency's internal samples are not independent experiment replications.

The precise field definitions, units, null behavior, and derivation formulas belong in `data_dictionary.yaml` and `metric_reconciliation_rules.yaml`.

## 6. Validation workflow

The intended workflow is:

1. **Read the governing sources.** Establish the applicable frozen design and benchmark identities before evaluating raw records.
2. **Discover candidate artifact bundles.** Traverse the raw scientific archive and register every candidate bundle, including unexpected nested locations and filename variations.
3. **Resolve expected-condition mapping.** Compare path-derived identity with artifact metadata. Keep actual candidates separate from the expected 162-condition matrix.
4. **Check artifact integrity.** Verify required artifact presence, readability, parseability, and record structure using the criteria in `validation_checks.yaml`.
5. **Check experiment and benchmark identity.** Reconcile UUIDs and verify benchmark size, exact question IDs, and question ordering against the frozen manifests where required.
6. **Check record alignment.** Compare prediction and trace question identities, counts, duplicates, missing records, and ordering where applicable.
7. **Reconcile evaluation.** Compare reported evaluation metrics with values recomputed from question-level predictions under the canonical correctness and aggregation rules.
8. **Validate computational accounting.** Check input/output/total token relationships, latency availability and consistency, inference-call counts, and all applicable strategy-specific stages/samples.
9. **Build canonical outputs.** Generate experiment-, question-, computation-, strategy-, paired-, and trace-level records while retaining source UUIDs and raw paths.
10. **Produce the validation report and summary.** Assign PASS, FAIL, or UNVERIFIED only with explicit supporting evidence and findings.

The exact checks, formulas, tolerances, applicability rules, and source priorities are not redefined in this README. They are specified in `validation_checks.yaml` and `metric_reconciliation_rules.yaml`.

## 7. Validation status semantics

Every applicable check and expected condition uses one of these statuses:

- **PASS** — direct evidence demonstrates that the defined requirement is satisfied.
- **FAIL** — direct evidence demonstrates that the requirement is violated, or an expected required artifact/condition is absent under the defined presence rule.
- **UNVERIFIED** — the evidence is missing, unreadable, ambiguous, or insufficient to establish PASS or FAIL.

A PASS must never be assigned merely because no problem was noticed. An absent expected condition must not receive a fabricated experiment UUID. A candidate artifact bundle is not equivalent to a validated experiment. A failed or unverified check must retain a concrete explanation and source reference.

Validation findings distinguish, as supported by evidence, among implementation defects, artifact/data problems, valid but unusual observations, and methodological/protocol discrepancies. Suspicious values are investigated, not silently corrected.

## 8. Metric and data preservation rules

- Raw artifacts under `results/01_raw/` are immutable inputs to this stage. Do not edit, rename, overwrite, or delete them as part of validation or canonicalization.
- Every canonical record must retain the source experiment UUID and enough source-path/record information to trace it to the raw artifact.
- Preserve reported metrics separately from recomputed and derived metrics. Do not overwrite a reported value with a recomputed value.
- Apply one canonical correctness layer consistently. Dataset-aware normalization and answer matching must follow the frozen evaluation implementation and the explicit reconciliation rules.
- Recompute metrics only from the appropriate underlying observations. For example, sample-level metrics require sample-level records; experiment-level aggregate values are not substitutes for question-level or sample-level evidence.
- Preserve missing, malformed, and contradictory source values as findings. Any justified correction belongs in a derived representation, must be documented, and must leave the original source intact.
- Use explicit numerators, denominators, units, and aggregation levels for computational-efficiency measures. Do not redefine a metric after inspecting results.
- Do not treat overlapping benchmark subsets as independent observations. Paired comparisons require exact shared question identities.
- RROC remains a cross-experiment macro-analysis metric and is deferred to Step 03. It is not calculated as an isolated experiment metric in this stage.

## 9. Relationship to later stages

Step 02 provides validated, traceable data for Step 03. It does not decide which scientific conclusions should be drawn.

| Step 02 output | Downstream use |
|---|---|
| `validation_report.json` and `validation_summary.md` | Establish which conditions and artifacts are validated, failed, or unverified; constrain the evidence available for analysis |
| `experiment_metrics.csv` | Experiment-level performance and computational summaries |
| `question_results.csv` | Question-level performance, cost, output-length, truncation, parsing, and benchmark-conditioned analyses |
| `computation_events.csv` | Complete stage/sample cost accounting and strategy-specific computational analyses |
| Self-Consistency diagnostics | Sample-level candidate availability, voting behavior, pass@k, and sample-cost analyses |
| Buffer-of-Thoughts diagnostics | Retrieval/template/fallback observations and stage-cost analyses |
| `paired_condition_comparisons.csv` | Matched question-level comparisons and inputs to protocol-governed paired analyses |
| `trace_index.csv` | Reproducible selection and inspection of raw traces for qualitative failure analysis |

Step 03 remains responsible for research-question-oriented descriptive and statistical analysis, cross-condition interpretation, failure-mechanism analysis, and cross-experiment RROC. All analyses must remain within the frozen design and statistical protocol.

## 10. Directory naming and document status

The approved directory name for this stage is `results/02_validate/`. The current `RESULTS_MANIFEST.yaml` contains an earlier provisional future-directory label, `02_validated/`. This README follows the later approved Step 02 structure; the naming clarification does not change the scientific design or raw archive. The manifest is not modified by this README-only deliverable.

This README documents the intended Step 02 workflow and output contracts. It is **not** evidence that validation has been executed, that any experiment has passed, or that the canonical outputs have been generated. Validation status must be established from the executed checks and their retained evidence.
