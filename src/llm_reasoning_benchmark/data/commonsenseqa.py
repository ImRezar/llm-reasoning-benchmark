"""
CommonsenseQA dataset loader.
"""

from __future__ import annotations

import csv
import random

from datasets import load_dataset

from .base import BaseDataset
from .question import Question


class CommonsenseQADataset(BaseDataset):
    """
    CommonsenseQA loader.
    """

    DATASET_NAME = "commonsenseqa"

    HF_DATASET = "tau/commonsense_qa"

    # Companion file produced by the oracle-filtering pipeline: maps
    # each selected question id to its assigned difficulty bucket
    # (easy / medium / hard). All ids come from the "validation" split, 
    # which matches this class's default split, so no extra pool
    # loading is needed beyond the normal load().
    DIFFICULTY_SPLIT_CSV = "commonsenseqa_final_split_10_20_50.csv"

    def __init__(
        self,
        split: str = "validation",
    ) -> None:

        self.split = split

        self._questions: list[Question] | None = None

    def load(
        self,
    ) -> list[Question]:

        if self._questions is not None:
            return self._questions

        dataset = load_dataset(
            self.HF_DATASET,
            split=self.split,
        )

        questions = []

        for index, sample in enumerate(dataset):

            labels = sample["choices"]["label"]
            texts = sample["choices"]["text"]

            choices = []

            for label, text in zip(labels, texts):
                choices.append(
                    f"{label}. {text}"
                )

            prompt = (
                sample["question"]
                + "\n\nChoices:\n"
                + "\n".join(choices)
            )

            answer_index = labels.index(
                sample["answerKey"]
            )

            answer_text = texts[answer_index]

            questions.append(
                Question(
                    id=sample["id"],
                    dataset=self.DATASET_NAME,
                    split=self.split,
                    task="commonsense_reasoning",
                    question=prompt,
                    answer=sample["answerKey"],
                    metadata={
                        "answer_key": sample["answerKey"],
                        "choices": choices,
                    },
                )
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
            min(
                n,
                len(self._questions),
            ),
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

        Reuses the existing load()/select() machinery unchanged;
        this method only reads the bucket-assignment CSV and
        attaches the labels.
        """

        path = csv_path or self.DIFFICULTY_SPLIT_CSV

        bucket_by_id: dict[str, str] = {}

        with open(path, newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                bucket_by_id[row["id"]] = row["bucket"]

        selected = self.select(
            list(bucket_by_id.keys())
        )

        for question in selected:
            question.metadata["difficulty_bucket"] = bucket_by_id[
                question.id
            ]

        bucket_order = {"easy": 0, "medium": 1, "hard": 2}

        selected.sort(
            key=lambda q: bucket_order.get(
                q.metadata["difficulty_bucket"],
                99,
            )
        )

        return selected

    def validate(
        self,
    ) -> None:

        if self._questions is None:
            self.load()

        for question in self._questions:

            if not question.question.strip():
                raise ValueError(
                    f"{question.id} has empty question."
                )

            if not question.answer.strip():
                raise ValueError(
                    f"{question.id} has empty answer."
                )
