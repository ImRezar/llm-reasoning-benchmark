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

        questions: list[Question] = []

        for sample in dataset:

            sample_id = str(
                sample["id"]
            )

            # In tasksource/proofwriter, the current Hugging Face
            # schema does not expose OWA/CWA as a dedicated field.
            # The world-assumption marker is encoded in the example ID,
            # e.g. "...-OWA-D0-..." or "...-CWA-D0-...".
            if "-OWA-" not in sample_id.upper():
                continue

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
                    id=sample_id,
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
                        "world_assumption": "OWA",
                    },
                )
            )

        self._questions = questions

        if not questions:
            raise ValueError(
                f"No OWA ProofWriter questions were loaded "
                f"for split={self.split!r}."
            )
        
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