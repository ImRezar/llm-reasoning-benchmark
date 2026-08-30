"""
Buffer-of-Thought inference runner.
"""

from __future__ import annotations

from pathlib import Path

from llm_reasoning_benchmark.prompting.buffer_of_thought.embeddings.sentence_transformer import (
    SentenceTransformerEmbeddingBackend,
)

from ..data.question import Question
from ..models import (
    BaseModel,
    GenerationConfig,
    GenerationResult,
)
from ..prompting.buffer_of_thought.loader import BufferLoader
from ..prompting.buffer_of_thought.retriever import TemplateRetriever
from ..prompting.buffer_of_thought.workflow import (
    BufferOfThoughtWorkflow,
)


class BufferOfThoughtRunner:
    """
    Executes the complete Buffer-of-Thought workflow.
    """

    def __init__(
        self,
        model: BaseModel,
        config: GenerationConfig,
    ) -> None:

        buffer_path = (
            Path(__file__).resolve().parent.parent
            / "prompting"
            / "buffer_of_thought"
            / "buffer.json"
        )

        print(
            "Looking for buffer at:",
            buffer_path,
        )
        print(
            "Exists:",
            buffer_path.exists(),
        )

        loader = BufferLoader(
            buffer_path
        )

        templates = loader.load()

        general_templates = [
            template
            for template in templates
            if template.is_general
        ]

        if not general_templates:
            raise ValueError(
                "BoT buffer contains no general fallback templates. "
                "The current BoT workflow requires at least one "
                "general fallback template."
            )

        embedding_backend = (
            SentenceTransformerEmbeddingBackend()
        )

        retriever = TemplateRetriever(
            templates=templates,
            embedding_backend=embedding_backend,
            similarity_threshold=0.7,
            top_k=1,
        )

        self.embedding_initialization_latency_seconds = (
            getattr(
                embedding_backend,
                "initialization_latency_seconds",
                None,
            )
        )

        self.retriever_initialization_latency_seconds = (
            getattr(
                retriever,
                "initialization_latency_seconds",
                None,
            )
        )

        # One-time initialization means the complete one-time
        # setup overhead.
        if (
            isinstance(
                self.embedding_initialization_latency_seconds,
                (int, float),
            )
            and isinstance(
                self.retriever_initialization_latency_seconds,
                (int, float),
            )
        ):
            self.bot_one_time_initialization_latency_seconds = (
                float(
                    self.embedding_initialization_latency_seconds
                )
                + float(
                    self.retriever_initialization_latency_seconds
                )
            )
        else:
            self.bot_one_time_initialization_latency_seconds = (
                self.retriever_initialization_latency_seconds
            )

        self.workflow = BufferOfThoughtWorkflow(
            model=model,
            config=config,
            retriever=retriever,
        )

        self.model = model

        self._metadata = {
            # ------------------------------------------------------
            # BoT configuration
            # ------------------------------------------------------

            "bot_buffer_size": len(
                templates
            ),

            "bot_general_template_count": len(
                general_templates
            ),

            "bot_embedding_initialization_latency_seconds": (
                self.embedding_initialization_latency_seconds
            ),

            "bot_retriever_initialization_latency_seconds": (
                self.retriever_initialization_latency_seconds
            ),

            "bot_one_time_initialization_latency_seconds": (
                self.bot_one_time_initialization_latency_seconds
            ),

            "bot_embedding_backend": (
                retriever.embedding_backend.metadata
                if hasattr(
                    retriever.embedding_backend,
                    "metadata",
                )
                else {
                    "backend":
                        retriever.embedding_backend
                        .__class__.__name__
                }
            ),

            "bot_similarity_threshold": (
                retriever.similarity_threshold
            ),

            "bot_top_k": (
                retriever.top_k
            ),
        }

    @property
    def prompting_strategy_name(
        self,
    ) -> str:
        return "buffer_of_thought"

    @property
    def inference_strategy_name(
        self,
    ) -> str:
        return "buffer_of_thought"

    def run(
        self,
        question: Question,
    ) -> GenerationResult:

        return self.workflow.run(
            question
        )

    @property
    def metadata(
        self,
    ) -> dict[str, object]:
        return dict(
            self._metadata
        )