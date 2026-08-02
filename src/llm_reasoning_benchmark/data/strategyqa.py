"""
StrategyQA dataset loader.
"""

from __future__ import annotations

import random

from datasets import load_dataset

from .base import BaseDataset
from .question import Question


class StrategyQADataset(BaseDataset):
    """
    StrategyQA loader.
    """

    DATASET_NAME = "strategyqa"

    HF_DATASET = "tasksource/strategy-qa"

    def __init__(
        self,
        split: str = "train",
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

            answer = (
                "yes"
                if sample["answer"]
                else "no"
            )

            question_id = sample.get(
                "id",
                f"strategyqa_{self.split}_{index}",
            )

            questions.append(
                Question(
                    id=str(question_id),
                    dataset=self.DATASET_NAME,
                    split=self.split,
                    task="commonsense_reasoning",
                    question=sample["question"],
                    answer=answer,
                    metadata={
                        "facts": sample.get("facts"),
                        "decomposition": sample.get("decomposition"),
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