"""
GSM8K dataset loader.

This module loads the GSM8K benchmark from Hugging Face and converts every
example into the project's canonical Question representation.
"""

from __future__ import annotations

import random
import re
from datasets import load_dataset

from .base import BaseDataset
from .question import Question


class GSM8KDataset(BaseDataset):
    """
    Loader for the GSM8K benchmark.
    """

    DATASET_NAME = "gsm8k"
    CONFIG_NAME = "main"

    def __init__(self, split: str = "test") -> None:
        self.split = split
        self._questions: list[Question] | None = None

    def load(self) -> list[Question]:
        """
        Load GSM8K and convert every example to Question objects.
        """
        
        if self._questions is not None:
            return self._questions
        
        dataset = load_dataset(
            self.DATASET_NAME,
            self.CONFIG_NAME,
            split=self.split,
        )

        questions: list[Question] = []

        for index, sample in enumerate(dataset):

            answer = self._extract_final_answer(sample["answer"])

            question = Question(
                id=f"gsm8k_{self.split}_{index}",
                dataset="gsm8k",
                split=self.split,
                task="mathematical_reasoning",
                question=sample["question"],
                answer=answer,
                metadata={
                    "reference_solution": sample["answer"],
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
        """
        Return a deterministic random sample.
        """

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
        """
        Validate dataset integrity.
        """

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

    @staticmethod
    def _extract_final_answer(answer_text: str) -> str:
        """
        Extract the final answer following '####'.
        """

        match = re.search(
            r"####\s*([-0-9.,]+)",
            answer_text,
        )

        if match is None:
            raise ValueError(
                "Unable to extract final answer from GSM8K example."
            )

        return (
            match.group(1)
            .replace(",", "")
            .strip()
        )