"""
GSM-Plus dataset loader.
"""

from __future__ import annotations
import random   
from datasets import load_dataset
import random
from .base import BaseDataset
from .question import Question


class GSMPlusDataset(BaseDataset):

    DATASET_NAME = "qintongli/GSM-Plus"

    def __init__(
        self,
        split: str = "test",
    ) -> None:

        self.split = split
        self._questions = None

    def load(self):

        if self._questions is not None:
            return self._questions

        dataset = load_dataset(
            self.DATASET_NAME,
            split=self.split,
        )

        questions = []

        for i, sample in enumerate(dataset):

            questions.append(

                Question(

                    id=f"gsm_plus_{self.split}_{i}",

                    dataset="gsm_plus",

                    split=self.split,

                    task="mathematical_reasoning",

                    question=sample["question"],

                    answer=str(sample["answer"]).strip(),

                    metadata={

                        "solution":
                            sample["solution"],

                        "perturbation_type":
                            sample["perturbation_type"],

                        "seed_question":
                            sample["seed_question"],

                        "seed_solution":
                            sample["seed_solution"],

                        "seed_answer":
                            sample["seed_answer"],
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