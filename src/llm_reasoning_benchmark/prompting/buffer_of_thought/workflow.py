"""
Buffer-of-Thought workflow.
"""

from __future__ import annotations

import re
import time
from dataclasses import replace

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

# The user-facing max_new_tokens experiment parameter is reserved for the
# final reasoning stage. Auxiliary BoT stages receive a fixed internal cap so
# a 512-token experimental reasoning budget does not truncate distillation or
# template instantiation before the final reasoning stage begins.
BOT_AUXILIARY_MAX_NEW_TOKENS = 1024

# ---------------------------------------------------------------------------
# BoT retrieval-query extraction
# ---------------------------------------------------------------------------


def _normalize_heading(text: str) -> str:
    """
    Normalize a possible Markdown/plain-text section heading.

    Examples:

        Generalized Restatement:
        **Generalized Restatement:**
        __Generalized Restatement:__
        ### Generalized Restatement
        ### **Generalized Restatement:**

    all become:

        generalized restatement
    """

    value = text.strip()

    # Remove Markdown heading markers.
    value = re.sub(
        r"^#{1,6}\s*",
        "",
        value,
    )

    # Remove Markdown emphasis markers surrounding the heading.
    value = value.strip()

    if value.startswith("**") and value.endswith("**"):
        value = value[2:-2].strip()

    if value.startswith("__") and value.endswith("__"):
        value = value[2:-2].strip()

    # Remove remaining leading/trailing emphasis tokens.
    value = value.strip("*_ \t")

    # A heading normally ends with a colon.
    value = value.rstrip(":").strip()

    return value.casefold()

_KNOWN_SECTION_HEADINGS = frozenset(
    {
        "key variables and parameters",
        "objective and constraints",
        "generalized restatement",
    }
)

def _is_section_heading(line: str) -> bool:
    """
    Return True only when `line` is one of the three known
    distillation section headings, in any of the Markdown/plain
    styles _normalize_heading accounts for.

    This is a closed-set check rather than a generic "looks like a
    heading" heuristic. A generic heuristic (short, colon-terminated,
    no terminal punctuation) false-positives on ordinary short
    content the model may legitimately write inside the Generalized
    Restatement section itself -- a line such as "Modular
    exponentiation:" is indistinguishable, under a generic heuristic,
    from a real section heading, and gets misclassified as the start
    of a new section. That truncates the restatement to nothing and
    silently falls back to using the full raw distillation text as the
    retrieval query.
    """
    stripped = line.strip()

    if not stripped:
        return False

    if stripped.startswith(("-", "*", "\u2022")):
        return False

    normalized = _normalize_heading(stripped)

    if not normalized:
        return False

    return normalized in _KNOWN_SECTION_HEADINGS

def _split_known_heading(line: str) -> tuple[str, str] | None:
    """
    If `line` begins with one of the known section headings followed
    by a colon, return (normalized_heading, rest_of_line) where
    rest_of_line is whatever text follows the colon on the same line
    (possibly empty). Returns None if the line does not start with a
    recognized heading.
    """
    stripped = line.strip()

    if ":" not in stripped:
        return None

    head, _, rest = stripped.partition(":")
    normalized = _normalize_heading(head)

    if normalized in _KNOWN_SECTION_HEADINGS:
        return normalized, rest.strip()

    return None


def _extract_retrieval_query(
    distillation_text: str,
) -> tuple[str, bool]:
    """
    Extract the content of the Generalized Restatement section.

    Returns:
        (query_text, label_found)

    The retrieval query is the generalized-restatement content only,
    not the complete distillation response.

    Extraction is performed line-by-line instead of relying on a single
    multiline regex. This makes the parser robust to the Markdown styles
    commonly produced by the auxiliary LLM:

        Generalized Restatement:
        **Generalized Restatement:**
        __Generalized Restatement:__
        ### Generalized Restatement
        ### **Generalized Restatement:**

    If the label is found but no usable content follows it, the full
    distillation text is returned as a diagnostic fallback.

    If the label cannot be found at all, the full distillation text is
    returned and `label_found=False`.
    """

    text = distillation_text.strip()

    if not text:
        return "", False

    lines = text.splitlines()

    for index, line in enumerate(lines):
        stripped = line.strip()

        same_line_rest = None

        if _normalize_heading(stripped) == "generalized restatement":
            start = index + 1
        else:
            match = _split_known_heading(stripped)
            if match and match[0] == "generalized restatement":
                same_line_rest = match[1]
                start = index + 1
            else:
                continue

        section_lines: list[str] = []

        if same_line_rest:
            section_lines.append(same_line_rest)

        for following_line in lines[start:]:
            following_stripped = following_line.strip()
            if not following_stripped:
                if section_lines:
                    section_lines.append("")
                continue
            if _is_section_heading(following_line):
                break
            section_lines.append(following_stripped)

        query = "\n".join(section_lines).strip()
        query = query.strip("*_ \t").strip()

        if query:
            return query, True

        return text, True

    # No usable heading found.
    return text, False

def _extract_section(text: str, heading: str) -> str | None:
    """
    Return the content of the named section (one of the three known
    distillation headings) from the raw distillation text, using the
    same heading-matching logic as _extract_retrieval_query. Returns
    None if that heading isn't found at all.
    """
    lines = text.strip().splitlines()
    for index, line in enumerate(lines):
        stripped = line.strip()
        same_line_rest = None
        if _normalize_heading(stripped) == heading:
            start = index + 1
        else:
            match = _split_known_heading(stripped)
            if match and match[0] == heading:
                same_line_rest = match[1]
                start = index + 1
            else:
                continue
        section_lines = [same_line_rest] if same_line_rest else []
        for following_line in lines[start:]:
            s = following_line.strip()
            if not s:
                if section_lines:
                    section_lines.append("")
                continue
            if _is_section_heading(following_line):
                break
            section_lines.append(s)
        return "\n".join(section_lines).strip() or None
    return None

def _sum_required(
    values: list[int | float | None],
    stage_name: str,
) -> int | float:
    """
    Sum required stage-cost values.

    All three BoT LLM stages are expected to execute and report
    concrete token/latency values. Missing accounting is therefore
    treated as an error rather than silently converted to zero.
    """

    if any(value is None for value in values):
        raise RuntimeError(
            f"BoT {stage_name} accounting is incomplete: {values!r}"
        )

    return sum(values)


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

    def _auxiliary_config(self) -> GenerationConfig:
        """
        Keep the experiment's max_new_tokens semantics attached only to the
        final reasoning stage. Distillation/instantiation use a fixed internal
        ceiling to avoid premature truncation of auxiliary stages.
        """
        return replace(
            self.config,
            max_new_tokens=BOT_AUXILIARY_MAX_NEW_TOKENS,
        )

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
            self._auxiliary_config(),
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
        original_question: str,
        dataset: str,
    ) -> tuple[RetrievalResult, str, bool]:

        retrieval_query, restatement_found = (
            _extract_retrieval_query(distillation.text)
        )

        key_variables = _extract_section(
            distillation.text,
            "key variables and parameters",
        )

        enriched_query = (
            f"{key_variables}\n{retrieval_query}"
            if key_variables
            else retrieval_query
        )

        retrieval_start = time.perf_counter()

        retrieved = self.retriever.retrieve(
            enriched_query,
            secondary_query=original_question,
            dataset=dataset,
        )

        retrieval_latency = time.perf_counter() - retrieval_start

        if not retrieved:

            return (
                RetrievalResult(
                    template=None,
                    similarity=None,
                    query_embedding_latency=(
                        retrieval_latency
                    ),
                ),
                enriched_query,
                restatement_found,
            )

        template, similarity = retrieved[0]

        return (
            RetrievalResult(
                template=template,
                similarity=similarity,
                query_embedding_latency=(
                    retrieval_latency
                ),
            ),
            enriched_query,
            restatement_found,
        )

    def _instantiate(
        self,
        retrieval: RetrievalResult,
        distillation: DistillationResult,
        original_question: str,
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
            f"Distilled problem:\n"
            f"{distillation.text}\n\n"
            f"Retrieved thought template:\n"
            f"{retrieval.template.template}"
        )

        if retrieval.template.is_general:

            prompt += (
                "\n\nOriginal problem (ground truth for the "
                "instantiation):\n"
                f"{original_question}"
            )

        result = self.model.generate(
            prompt,
            self._auxiliary_config(),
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

        retrieval, retrieval_query, restatement_found = (
            self._retrieve(
                distillation,
                question.question,
                question.dataset,
            )
)

        if retrieval.template is None:
            raise RuntimeError(
                "BoT retrieval returned no template. "
                "The current experiment requires a general "
                "fallback template so that the instantiation "
                "LLM call is always executed."
            )

        instantiated = self._instantiate(
            retrieval,
            distillation,
            question.question,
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
            thought_template=retrieval.template.template,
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

        retrieval_latency = (retrieval.query_embedding_latency or 0.0)

        # Aggregate TRUE compute cost across every stage that
        # actually ran. Reporting only the final stage's cost (the
        # previous behavior) undercounts BoT's real compute cost by
        # up to 3x, since distillation always runs and instantiation
        # runs whenever a template is retrieved -- the same class of
        # bug fixed for self-consistency.
        result.input_tokens = _sum_required(
            [
                distillation.input_tokens,
                instantiated.input_tokens,
                final_input_tokens,
            ],
            "input-token",
        )

        result.output_tokens = _sum_required(
            [
                distillation.output_tokens,
                instantiated.output_tokens,
                final_output_tokens,
            ],
            "output-token",
        )

        llm_latency = _sum_required(
            [
                distillation.latency,
                instantiated.latency,
                final_latency,
            ],
            "LLM latency",
        )

        retrieval_latency = (
            retrieval.query_embedding_latency
            or 0.0
        )

        total_per_example_latency = (
            llm_latency
            + retrieval_latency
        )

        result.latency = (
            total_per_example_latency
        )

        # Defensive: transformers_backend.py constructs GenerationResult
        # without passing metadata=, so it may be None rather than {}.
        result.metadata = result.metadata or {}

        template = retrieval.template
        retrieval_mode = getattr(
            self.retriever,
            "last_retrieval_mode",
            None,
        )
        retrieval_query_source = getattr(
            self.retriever,
            "last_retrieval_query_source",
            None,
        )

        # Temporary BoT metadata.
        # These attributes will later be moved into
        # experiment serialization.

        result.metadata["bot_distillation"] = (
            distillation.text
        )

        result.metadata["bot_similarity"] = (
            retrieval.similarity
        )

        template = retrieval.template

        result.metadata["bot_template"] = template.template
        result.metadata["bot_template_category"] = template.category
        result.metadata["bot_template_is_general"] = template.is_general
        result.metadata["bot_used_general_fallback"] = template.is_general
        result.metadata["bot_retrieval_mode"] = retrieval_mode
        result.metadata["bot_retrieval_query_source"] = retrieval_query_source

        result.metadata["bot_instantiation"] = (
            instantiated.text
        )

        # Diagnostic fields for the retrieval fix specifically: what
        # text was actually embedded as the query, and whether the
        # model followed the requested labeled distillation format.
        # Needed to verify the fix is doing what it's supposed to
        # once real similarity scores can be observed again.
        result.metadata["bot_retrieval_query"] = retrieval_query
        result.metadata["bot_restatement_label_found"] = restatement_found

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

        result.metadata["bot_auxiliary_max_new_tokens"] = BOT_AUXILIARY_MAX_NEW_TOKENS
        result.metadata["bot_final_reasoning_max_new_tokens"] = self.config.max_new_tokens

        # Per-stage cost breakdown, for auditing/debugging the
        # aggregation above independently of the summed totals.
        result.metadata["bot_stage_costs"] = {
            "distillation": {
                "input_tokens": (
                    distillation.input_tokens
                ),
                "output_tokens": (
                    distillation.output_tokens
                ),
                "latency": (
                    distillation.latency
                ),
            },

            "retrieval": {
                "input_tokens": 0,
                "output_tokens": 0,
                "latency": retrieval_latency,
            },

            "instantiation": {
                "input_tokens": (
                    instantiated.input_tokens
                ),
                "output_tokens": (
                    instantiated.output_tokens
                ),
                "latency": (
                    instantiated.latency
                ),
            },

            "final_reasoning": {
                "input_tokens": (
                    final_input_tokens
                ),
                "output_tokens": (
                    final_output_tokens
                ),
                "latency": (
                    final_latency
                ),
            },
        }

        result.metadata["bot_llm_call_count"] = 3

        # ----------------------------------------------------------
        # LLM-only inference accounting
        # ----------------------------------------------------------

        result.metadata["bot_total_llm_input_tokens"] = result.input_tokens

        result.metadata["bot_total_llm_output_tokens"] = result.output_tokens

        result.metadata["bot_total_llm_latency_seconds"] = llm_latency

        # ----------------------------------------------------------
        # Retrieval accounting
        # ----------------------------------------------------------

        result.metadata["bot_retrieval_latency_seconds"] = retrieval_latency

        # ----------------------------------------------------------
        # Complete per-example BoT execution latency
        # ----------------------------------------------------------

        result.metadata["bot_total_per_example_latency_seconds"] = total_per_example_latency

        result.metadata["bot_inference_latency_seconds"] = total_per_example_latency

        return result
