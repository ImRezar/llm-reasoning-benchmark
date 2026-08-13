"""
Buffer-of-Thought workflow.
"""

from __future__ import annotations

from ..base import PromptStrategy
from ..template_loader import load_template
from ...answer_types import answer_type_for_dataset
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
)


def _sum_ignoring_none(
    values: list[int | float | None],
) -> int | float:
    """
    Sum per-stage cost values, treating None as "this stage didn't
    run" (contributes 0) rather than "accounting incomplete".

    This is intentionally different from the None-propagates
    convention used in metrics.py/self_consistency.py: there, None
    means data that SHOULD exist is missing. Here, None on
    InstantiationResult specifically and only means the instantiation
    stage was legitimately skipped (no template retrieved), since
    TransformersModel.generate() always returns concrete int/float
    costs for any call that actually happened. Distillation and the
    final reasoning call always run, so their cost fields should
    never legitimately be None in practice.
    """

    return sum(value for value in values if value is not None)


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
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            latency=result.latency,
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

            # Only reachable if the buffer has zero general-fallback
            # templates configured (see retriever.py) -- with at
            # least one is_general=True entry present, this stage
            # always has some template to instantiate, matching the
            # paper's guaranteed fallback for novel tasks.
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
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            latency=result.latency,
        )

    def _embedding_backend_metadata(
        self,
    ) -> dict[str, object]:
        """
        Prefer the backend's own .metadata property (model name,
        embedding dimension, device, etc.) when it exposes one --
        e.g. SentenceTransformerEmbeddingBackend -- falling back to
        just the class name for backends that don't (e.g. a simple
        dummy backend used for testing).
        """

        backend = self.retriever.embedding_backend

        if hasattr(backend, "metadata"):
            return dict(backend.metadata)

        return {"backend": backend.__class__.__name__}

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

        answer_type = answer_type_for_dataset(
            question.dataset
        )

        final_template = load_template(
            "buffer_of_thought_final",
            answer_type,
        )

        final_prompt = final_template.format(
            question=question.question,
            thought_template=instantiated.text,
        )

        result = self.model.generate(
            final_prompt,
            self.config,
        )

        result.prompt = final_prompt

        # Capture each stage's individual cost BEFORE overwriting
        # result's own fields with the aggregate, so the breakdown
        # can still be recorded in metadata below.
        final_input_tokens = result.input_tokens
        final_output_tokens = result.output_tokens
        final_latency = result.latency

        # Aggregate TRUE compute cost across every stage that
        # actually ran. Reporting only the final stage's cost (the
        # previous behavior) undercounts BoT's real compute cost by
        # up to 3x, since distillation always runs and instantiation
        # runs whenever a template is retrieved -- the same class of
        # bug fixed for self-consistency.
        result.input_tokens = _sum_ignoring_none(
            [
                distillation.input_tokens,
                instantiated.input_tokens,
                final_input_tokens,
            ]
        )

        result.output_tokens = _sum_ignoring_none(
            [
                distillation.output_tokens,
                instantiated.output_tokens,
                final_output_tokens,
            ]
        )

        result.latency = _sum_ignoring_none(
            [
                distillation.latency,
                instantiated.latency,
                final_latency,
            ]
        )

        # Defensive: transformers_backend.py constructs GenerationResult
        # without passing metadata=, so it may be None rather than {}.
        result.metadata = result.metadata or {}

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

        result.metadata["bot_used_general_fallback"] = (
            None
            if retrieval.template is None
            else retrieval.template.is_general
        )

        result.metadata["bot_instantiation"] = (
            instantiated.text
        )

        result.metadata["embedding_backend"] = (
            self._embedding_backend_metadata()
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

        # Per-stage cost breakdown, for auditing/debugging the
        # aggregation above independently of the summed totals.
        result.metadata["bot_stage_costs"] = {
            "distillation": {
                "input_tokens": distillation.input_tokens,
                "output_tokens": distillation.output_tokens,
                "latency": distillation.latency,
            },
            "instantiation": {
                "input_tokens": instantiated.input_tokens,
                "output_tokens": instantiated.output_tokens,
                "latency": instantiated.latency,
            },
            "final_reasoning": {
                "input_tokens": final_input_tokens,
                "output_tokens": final_output_tokens,
                "latency": final_latency,
            },
        }

        return result
