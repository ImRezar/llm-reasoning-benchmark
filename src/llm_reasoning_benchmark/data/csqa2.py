"""
CommonsenseQA 2.0 dataset loader.
"""

from __future__ import annotations

import random

from datasets import load_dataset

from .base import BaseDataset
from .question import Question


class CSQA2Dataset(BaseDataset):
    """
    Loader for CommonsenseQA 2.0.
    """

    DATASET_NAME = "tasksource/commonsense_qa_2.0"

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
            self.DATASET_NAME,
            split=self.split,
        )

        questions: list[Question] = []

        for index, sample in enumerate(dataset):

            answer = str(sample["answer"]).strip()

            question = Question(
                id=f"csqa2_{self.split}_{index}",
                dataset="csqa2",
                split=self.split,
                task="commonsense_reasoning",
                question=sample["question"],
                answer=answer,
                metadata={
                    "difficulty": "unknown",
                },
            )

            questions.append(question)

        self._questions = questions

        return questions

    def sample(
        self,
        n: int,
        seed: int = 42,
    ) -> list[Question]:

        if self._questions is None:
            self.load()

        assert self._questions is not None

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

    def validate(
        self,
    ) -> None:

        if self._questions is None:
            self.load()

        assert self._questions is not None

        for question in self._questions:

            if not question.question.strip():

                raise ValueError(
                    f"{question.id} has empty question."
                )

            if str(question.answer).strip() == "":

                raise ValueError(
                    f"{question.id} has empty answer."
                )