"""
Buffer-of-Thought workflow.
"""

from __future__ import annotations

from ..base import PromptStrategy
from ...data.question import Question
from ...models import (
    BaseModel,
    GenerationConfig,
    GenerationResult,
)

from .results import (
    DistillationResult,
    RetrievalResult,
    InstantiationResult,
)

from .retriever import TemplateRetriever

from .prompts import (
    DISTILLATION_PROMPT,
    INSTANTIATION_PROMPT,
    FINAL_REASONING_PROMPT,
)


class BufferOfThoughtWorkflow:
    """
    Complete BoT workflow.
    """

    def __init__(
        self,
        model: BaseModel,
        config: GenerationConfig,
        retriever: TemplateRetriever,
    ) -> None:

        self.model = model
        self.config = config
        self.retriever = retriever

    def _distill(
        self,
        question: Question,
    ) -> DistillationResult:

        prompt = (
            f"{DISTILLATION_PROMPT}\n\n"
            f"{question.question}"
        )

        result = self.model.generate(
            prompt,
            self.config,
        )

        return DistillationResult(
            text=result.response,
        )

    def _retrieve(
        self,
        distillation: DistillationResult,
    ) -> RetrievalResult:

        retrieved = self.retriever.retrieve(
            distillation.text,
        )

        if not retrieved:

            return RetrievalResult(
                template=None,
                similarity=None,
            )

        template, similarity = retrieved[0]

        return RetrievalResult(
            template=template,
            similarity=similarity,
        )

    def _instantiate(
        self,
        retrieval: RetrievalResult,
        distillation: DistillationResult,
    ) -> InstantiationResult:

        if retrieval.template is None:

            return InstantiationResult(
                text="",
            )

        prompt = (
            f"{INSTANTIATION_PROMPT}\n\n"
            f"{distillation.text}\n\n"
            f"{retrieval.template.template}"
        )

        result = self.model.generate(
            prompt,
            self.config,
        )

        return InstantiationResult(
            text=result.response,
        )

    def run(
        self,
        question: Question,
    ) -> GenerationResult:

        distillation = self._distill(
            question,
        )

        retrieval = self._retrieve(
            distillation,
        )

        instantiated = self._instantiate(
            retrieval,
            distillation,
        )

        final_prompt = (
            f"{FINAL_REASONING_PROMPT}\n\n"
            f"Question:\n"
            f"{question.question}\n\n"
            f"Thought Template:\n"
            f"{instantiated.text}"
        )

        result = self.model.generate(
            final_prompt,
            self.config,
        )

        result.prompt = final_prompt

        # Temporary BoT metadata.
        # These attributes will later be moved into
        # experiment serialization.

        result.metadata["bot_distillation"] = (
            distillation.text
        )

        result.metadata["bot_similarity"] = (
            retrieval.similarity
        )

        result.metadata["bot_template"] = (
            None
            if retrieval.template is None
            else retrieval.template.template
        )

        result.metadata["bot_instantiation"] = (
            instantiated.text
        )
    
        result.metadata["embedding_backend"] = (
            self.retriever.embedding_backend.__class__.__name__
        )

        result.metadata["similarity_threshold"] = (
            self.retriever.similarity_threshold
        )

        result.metadata["top_k"] = (
            self.retriever.top_k
        )

        result.metadata["buffer_size"] = (
            len(self.retriever.templates)
        )

        return result