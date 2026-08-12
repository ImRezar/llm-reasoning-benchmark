"""
Abstract interface for prompting strategies.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..answer_types import answer_type_for_dataset
from ..data.question import Question
from .template_loader import load_template


class PromptStrategy(ABC):
    """
    Base class for prompting strategies.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """ Unique prompting strategy name. """

    def build(self, question: Question) -> str:
        """
        Construct the prompt presented to the model.

        Shared here rather than repeated per subclass: every strategy
        that uses a single static template (direct, cot, cod,
        plan_and_solve) follows the identical pattern of loading the
        template matching (this strategy's name, this question's
        answer type) and formatting it with the question text.
        Selecting by answer type -- not by question.task -- matters:
        a single task label like "logical_reasoning" spans both
        multiple-choice (ReClor/LogiQA2) and true/false/unknown
        (ProofWriter) datasets. See answer_types.py.

        Strategies that don't fit this pattern (Buffer-of-Thought's
        multi-stage workflow) don't inherit from this shared
        implementation; they override build() directly.
        """

        answer_type = answer_type_for_dataset(
            question.dataset
        )

        template = load_template(
            self.name,
            answer_type,
        )

        return template.format(
            question=question.question
        )
