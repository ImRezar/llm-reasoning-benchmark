"""
ReClor dataset loader.
"""

from __future__ import annotations

import csv
import random

from datasets import load_dataset

from .base import BaseDataset
from .question import Question


class ReClorDataset(BaseDataset):
    """
    Loader for ReClor.
    """

    DATASET_NAME = "ReClor"

    HF_DATASET = "sxiong/ReClor"

    # "test" deliberately excluded: ReClor's test split has label=-1
    # for every item (hidden/placeholder gold answers, standard
    # practice so the split can be used for leaderboard submission
    # rather than local scoring). Confirmed empirically: all 36
    # test-split items in the oracle-filtering candidate pool showed
    # gold_answer='D' -- not because D happened to be correct 36/36
    # times, but because two different pieces of downstream code
    # mishandled label=-1 in two different ways (chr(65 + -1) = '@'
    # here; Python's letters[-1] negative-index wraparound produced a
    # constant 'D' in an earlier pipeline stage). Only train and
    # validation have real, usable labels.
    POOL_SPLITS = ["train", "validation"]

    DIFFICULTY_SPLIT_CSV = "reclor_final_split_10_20_50.csv"

    def __init__(
        self,
        split: str | None = None,
    ) -> None:

        # None (the default) means "load every pool split combined"
        # (train + validation only -- see POOL_SPLITS). Pass an
        # explicit split to load just that one; passing "test" is
        # allowed but every returned Question will have label=-1
        # filtered out by _build_question, so it will yield nothing
        # usable -- there is no way to get real ReClor test-split
        # labels from this dataset.
        self.split = split
        self._questions: list[Question] | None = None

    def _build_question(
        self,
        sample: dict,
        split: str,
        index: int,
    ) -> Question | None:

        label = int(sample["label"])

        # Defensive guard: label=-1 means no real gold answer is
        # available for this item (see POOL_SPLITS note above). Skip
        # it rather than silently producing a bogus answer -- this
        # should only ever trigger for split="test" (excluded by
        # default already), but guards against any unexpected
        # invalid-label items surfacing in train/validation too.
        if label < 0:
            return None

        choices = sample["answers"]
        question_text = (
            sample["context"]
            + "\n\n"
            + sample["question"]
            + "\n\n"
            + "\n".join(
                f"{chr(65+i)}. {choice}"
                for i, choice in enumerate(choices)
            )
        )

        # Gold answer is the LETTER, matching the A/B/C/D format the
        # prompt actually presents -- storing the choice text instead
        # (as before) made every correctly-answered question score as
        # wrong, since the model naturally answers with a letter.
        answer_letter = chr(65 + label)

        return Question(
            id=sample.get(
                "id_string",
                f"reclor_{split}_{index}",
            ),
            dataset="reclor",
            split=split,
            task="logical_reasoning",
            question=question_text,
            answer=answer_letter,
            metadata={
                "choices": choices,
                "label": label,
                "answer_text": choices[label],
            },
        )

    def load(
        self,
    ) -> list[Question]:

        if self._questions is not None:
            return self._questions

        splits_to_load = (
            [self.split] if self.split else self.POOL_SPLITS
        )

        questions: list[Question] = []
        skipped_invalid_label = 0

        for split in splits_to_load:
            dataset = load_dataset(
                self.HF_DATASET,
                split=split,
            )
            for index, sample in enumerate(dataset):
                question = self._build_question(
                    sample,
                    split,
                    index,
                )
                if question is None:
                    skipped_invalid_label += 1
                    continue
                questions.append(question)

        if skipped_invalid_label:
            print(
                f"ReClorDataset: skipped {skipped_invalid_label} "
                "item(s) with label=-1 (no usable gold answer)."
            )

        self._questions = questions
        return questions

    def sample(
        self,
        n: int,
        seed: int = 42,
    ) -> list[Question]:
        if self._questions is None:
            self.load()
        rng = random.Random(seed)
        return rng.sample(
            self._questions,
            min(n, len(self._questions)),
        )

    def select(
        self,
        ids: list[str],
    ) -> list[Question]:

        if self._questions is None:
            self.load()

        lookup = {
            question.id: question
            for question in self._questions
        }
        return [
            lookup[id_]
            for id_ in ids
        ]

    def load_difficulty_filtered(
        self,
        csv_path: str | None = None,
    ) -> list[Question]:
        """
        Load the final oracle-filtered benchmark split (10 easy /
        20 medium / 50 hard), tagging each returned Question with
        its difficulty bucket in metadata["difficulty_bucket"].

        Relies on load()/select() already covering every pool split
        by default -- no separate pool-loading path needed anymore.
        """
        path = csv_path or self.DIFFICULTY_SPLIT_CSV

        bucket_by_id: dict[str, str] = {}
        with open(path, newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                bucket_by_id[row["id"]] = row["bucket"]

        selected = self.select(list(bucket_by_id.keys()))

        for question in selected:
            question.metadata["difficulty_bucket"] = bucket_by_id[
                question.id
            ]

        bucket_order = {"easy": 0, "medium": 1, "hard": 2}
        selected.sort(
            key=lambda q: bucket_order.get(
                q.metadata["difficulty_bucket"], 99
            )
        )

        return selected

    def validate(
        self,
    ) -> None:

        if self._questions is None:
            self.load()

        for q in self._questions:

            if not q.question.strip():

                raise ValueError(
                    f"{q.id} has empty question."
                )
            if not q.answer.strip():
                raise ValueError(
                    f"{q.id} has empty answer."
                )
