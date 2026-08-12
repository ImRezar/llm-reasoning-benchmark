"""
Shared dataset -> answer-type classification.

Used by both the parsing package (to know how to extract an answer
from a model response) and the prompting package (to know which
template variant to present). A dataset's `task` field is NOT a
reliable routing key: "logical_reasoning" covers both ReClor/LogiQA2
(multiple-choice) and ProofWriter (true/false/unknown), and
"commonsense_reasoning" covers both CommonsenseQA (multiple-choice)
and StrategyQA/CSQA2 (yes/no). Routing must be per-dataset, and this
module is the single place that mapping is defined.
"""

from __future__ import annotations

NUMERIC = "numeric"
MULTIPLE_CHOICE = "multiple_choice"
YES_NO = "yes_no"
TRUE_FALSE_UNKNOWN = "true_false_unknown"

NUMERIC_DATASETS = {"gsm8k", "gsm_plus", "math"}
MULTIPLE_CHOICE_DATASETS = {"reclor", "logicqa2", "commonsenseqa"}
YES_NO_DATASETS = {"strategyqa", "csqa2"}
TRUE_FALSE_UNKNOWN_DATASETS = {"proofwriter"}

# Valid choice letters per MCQ dataset (ReClor/LogiQA2 are 4-choice,
# CommonsenseQA is 5-choice). Used by the parser; prompt templates
# don't need this, since the choice list is already embedded in
# question.question by the loaders.
MULTIPLE_CHOICE_LETTERS = {
    "reclor": "ABCD",
    "logicqa2": "ABCD",
    "commonsenseqa": "ABCDE",
}

_DATASET_TO_ANSWER_TYPE = {
    **{name: NUMERIC for name in NUMERIC_DATASETS},
    **{name: MULTIPLE_CHOICE for name in MULTIPLE_CHOICE_DATASETS},
    **{name: YES_NO for name in YES_NO_DATASETS},
    **{name: TRUE_FALSE_UNKNOWN for name in TRUE_FALSE_UNKNOWN_DATASETS},
}


def answer_type_for_dataset(dataset: str) -> str:
    """
    Return the canonical answer-type string for a dataset name.

    Raises ValueError for an unrecognized dataset rather than
    guessing, since silently defaulting to the wrong answer type
    (e.g. treating a new MCQ dataset as numeric) would misroute both
    prompting and parsing without any visible error.
    """

    normalized = (dataset or "").strip().lower()

    if normalized not in _DATASET_TO_ANSWER_TYPE:
        raise ValueError(
            f"No answer-type mapping for dataset {dataset!r}. "
            "Add it to NUMERIC_DATASETS / MULTIPLE_CHOICE_DATASETS / "
            "YES_NO_DATASETS / TRUE_FALSE_UNKNOWN_DATASETS in "
            "answer_types.py."
        )

    return _DATASET_TO_ANSWER_TYPE[normalized]
