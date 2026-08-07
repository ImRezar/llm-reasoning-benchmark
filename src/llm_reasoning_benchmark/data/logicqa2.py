"""
LogicQA 2.0 dataset loader.
"""
from __future__ import annotations
import csv
import json
import random
import requests
from .base import BaseDataset
from .question import Question


class LogicQA2Dataset(BaseDataset):
    """
    Loader for LogicQA 2.0.
    """
    DATASET_NAME = "LogicQA2"

    # NOTE: the original HF_DATASET path ("datatune/LogiQA2.0") no longer
    # loads -- the `datasets` library dropped support for script-based
    # datasets, and this repo ships a loading script rather than Parquet.
    # Pulling the plain JSON-lines files directly from the paper's
    # official GitHub repo instead, which is what the oracle-filtering
    # pipeline used to build the difficulty pool this class reads from.
    GITHUB_BASE_URL = (
        "https://raw.githubusercontent.com/csitfun/LogiQA2.0/"
        "main/logiqa/DATA/LOGIQA/"
    )

    # Splits actually present in the oracle-filtered candidate pool /
    # the final difficulty-split CSV. Loaded by default (split=None)
    # so that .load() always has everything the CSV's ids could refer
    # to, without callers needing to know to call a separate method.
    POOL_SPLITS = ["train", "test"]

    DIFFICULTY_SPLIT_CSV = "logicqa2_final_split_10_20_50.csv"

    def __init__(
        self,
        split: str | None = None,
    ) -> None:
        # None (the default) means "load every pool split combined".
        # Pass an explicit split (e.g. "test") to load just that one
        # split, matching the old single-split behavior.
        self.split = split
        self._questions: list[Question] | None = None

    @staticmethod
    def _contains_chinese(text: str) -> bool:
        """
        Return True if the text contains any Chinese character.
        """
        return any("\u4e00" <= ch <= "\u9fff" for ch in text)

    def _fetch_split_rows(
        self,
        split: str,
    ) -> list[dict]:
        """
        Download and parse one split's JSON-lines file from GitHub.
        """
        url = f"{self.GITHUB_BASE_URL}{split}.txt"
        response = requests.get(url)
        response.raise_for_status()

        rows = []
        for line in response.text.strip().splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return rows

    def _build_question(
        self,
        sample: dict,
        split: str,
        index: int,
    ) -> Question | None:
        """
        Convert one raw LogiQA2 record into a Question, or return
        None if it should be skipped (malformed / Chinese-language).

        NOTE: earlier versions of this method tried to json.loads()
        the `text` field before reading it, on the assumption it might
        be a JSON string nested inside a generic column -- that was
        only true for the old, now-abandoned HF script-based loading
        path. Rows fetched directly from GitHub already have `text`,
        `question`, and `options` as plain top-level fields, and
        `text` is the natural-language passage itself (not JSON), so
        that unwrap step always failed and silently discarded every
        row. Removed.
        """
        if "options" not in sample:
            return None

        if (
            self._contains_chinese(sample.get("text", ""))
            or self._contains_chinese(sample.get("question", ""))
            or any(
                self._contains_chinese(option)
                for option in sample.get("options", [])
            )
        ):
            return None

        options = sample["options"]
        answer_index = int(sample["answer"])

        question_text = (
            sample["text"]
            + "\n\nQuestion: "
            + sample["question"]
            + "\n\nChoices:\n"
            + "\n".join(
                f"{chr(65 + i)}. {option}"
                for i, option in enumerate(options)
            )
        )

        # Gold answer is the LETTER, matching the A/B/C/D format the
        # prompt actually presents -- storing the choice text instead
        # (as before) made every correctly-answered question score as
        # wrong, since the model naturally answers with a letter.
        # answer_label already computed this; just use it as the
        # actual answer instead of leaving it stranded in metadata.
        answer_letter = chr(65 + answer_index)

        return Question(
            id=f"logicqa2_{split}_{index}",
            dataset="logicqa2",
            split=split,
            task="logical_reasoning",
            question=question_text,
            answer=answer_letter,
            metadata={
                "options": options,
                "answer_index": answer_index,
                "answer_label": answer_letter,
                "answer_text": options[answer_index],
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
        skipped = 0

        for split in splits_to_load:
            raw_rows = self._fetch_split_rows(split)
            for index, sample in enumerate(raw_rows):
                question = self._build_question(
                    sample,
                    split,
                    index,
                )
                if question is None:
                    skipped += 1
                    continue
                questions.append(question)

        print(
            f"Loaded {len(questions)} questions "
            f"(skipped {skipped} malformed/non-English examples)."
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
        return [lookup[id_] for id_ in ids]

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
                raise ValueError(f"{q.id} has empty question.")
            if not q.answer.strip():
                raise ValueError(f"{q.id} has empty answer.")
