"""
ProofWriter dataset loader.
"""

from __future__ import annotations

import random

from datasets import load_dataset

from .base import BaseDataset
from .question import Question


class ProofWriterDataset(BaseDataset):
    """
    Loader for ProofWriter.
    """

    DATASET_NAME = "proofwriter"

    HF_DATASET = "tasksource/proofwriter"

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

        for sample in dataset:

            prompt = (
                "Context:\n"
                + sample["theory"]
                + "\n\nQuestion:\n"
                + sample["question"]
                + "\n\n"
                + "Answer with one of:\n"
                + "True\n"
                + "False\n"
                + "Unknown"
            )

            questions.append(

                Question(
                    id=sample["id"],
                    dataset="proofwriter",
                    split=self.split,
                    task="logical_reasoning",
                    question=prompt,
                    answer=sample["answer"],
                    metadata={
                        "proof_depth": sample["QDep"],
                        "maximum_depth": sample["maxD"],
                        "number_of_facts": sample["NFact"],
                        "number_of_rules": sample["NRule"],
                        "proof_length": sample["QLen"],
                        "proofs": sample["allProofs"],
                        "configuration": sample["config"],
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