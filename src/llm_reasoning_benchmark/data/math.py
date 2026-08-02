"""
Competition MATH dataset loader.
"""

from __future__ import annotations

from datasets import load_dataset
import random
from .base import BaseDataset
from .question import Question


class MathDataset(BaseDataset):

    DATASET_NAME = "jeggers/competition_math"

    def __init__(
        self,
        split: str = "test",
    ):

        self.split = split
        self._questions = None

    def load(self):

        if self._questions is not None:
            return self._questions

        dataset = load_dataset(

            self.DATASET_NAME,

            "numeric",

            split=self.split,
        )

        questions = []

        for i, sample in enumerate(dataset):

            questions.append(

                Question(

                    id=f"math_{self.split}_{i}",

                    dataset="math",

                    split=self.split,

                    task="mathematical_reasoning",

                    question=sample["problem"],

                    answer=str(
                        sample["extracted_solution"]
                    ).strip(),

                    metadata={

                        "solution":
                            sample["solution"],

                        "subject":
                            sample["type"],

                        "difficulty":
                            sample["level"],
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

        assert self._questions is not None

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


    def validate(self) -> None:

        if self._questions is None:
            self.load()

        assert self._questions is not None

        for question in self._questions:

            if not question.question.strip():
                raise ValueError(
                    f"{question.id} has an empty question."
                )

            if str(question.answer).strip() == "":
                raise ValueError(
                    f"{question.id} has an empty answer."
                )