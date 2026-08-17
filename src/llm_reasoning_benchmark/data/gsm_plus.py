"""
GSM-Plus dataset loader.
"""

from __future__ import annotations
import random
from collections import Counter
from datasets import load_dataset
from .base import BaseDataset
from .question import Question


class GSMPlusDataset(BaseDataset):

    DATASET_NAME = "qintongli/GSM-Plus"

    # Placeholder values seen (or plausible) in place of a real answer
    # for perturbation types like "critical thinking", which
    # deliberately construct unsolvable/under-specified problems.
    # Checked case-insensitively against the stringified answer, not
    # just against Python None -- some HF datasets serialize missing
    # values as the literal text "None"/"nan"/etc. rather than a true
    # null, in which case `sample["answer"] is None` never fires even
    # though str(sample["answer"]) still produces junk.
    NULL_ANSWER_PLACEHOLDERS = {"none", "nan", "null", "n/a"}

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
        skipped_missing_answer = 0
        skipped_by_perturbation_type: Counter = Counter()

        for i, sample in enumerate(dataset):

            raw_answer = sample["answer"]

            answer_text = (
                ""
                if raw_answer is None
                else str(raw_answer).strip()
            )

            if (
                not answer_text
                or answer_text.lower()
                in self.NULL_ANSWER_PLACEHOLDERS
            ):
                skipped_missing_answer += 1
                skipped_by_perturbation_type[
                    sample.get("perturbation_type", "<unknown>")
                ] += 1
                continue

            questions.append(
                Question(
                    id=f"gsm_plus_{self.split}_{i}",
                    dataset="gsm_plus",
                    split=self.split,
                    task="mathematical_reasoning",
                    question=sample["question"],
                    answer=answer_text,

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

        if skipped_missing_answer:
            print(
                f"GSMPlusDataset: skipped {skipped_missing_answer} "
                "item(s) with a missing/placeholder gold answer. "
                f"By perturbation_type: {dict(skipped_by_perturbation_type)}"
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
