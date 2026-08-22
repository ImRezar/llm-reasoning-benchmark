"""
Buffer-of-Thought inference runner.
"""

from __future__ import annotations

from llm_reasoning_benchmark.prompting.buffer_of_thought.embeddings.sentence_transformer import SentenceTransformerEmbeddingBackend

from ..data.question import Question
from ..models import (
    BaseModel,
    GenerationConfig,
    GenerationResult,
)
from ..prompting.buffer_of_thought.workflow import (
    BufferOfThoughtWorkflow,
)
from ..prompting.buffer_of_thought.loader import BufferLoader
from ..prompting.buffer_of_thought.retriever import TemplateRetriever
from ..prompting.buffer_of_thought.embeddings.dummy import (
    DummyEmbeddingBackend,
)
from pathlib import Path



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

        print("Looking for buffer at:", buffer_path)
        print("Exists:", buffer_path.exists())

        loader = BufferLoader(buffer_path)

        templates = loader.load()

        retriever = TemplateRetriever(
            templates=templates,
            embedding_backend=SentenceTransformerEmbeddingBackend(),
            similarity_threshold=0.75,
            top_k=1,
        )

        self.workflow = BufferOfThoughtWorkflow(
            model=model,
            config=config,
            retriever=retriever,
        )

        self.model = model
        
    @property
    def prompting_strategy_name(self) -> str:
        return "buffer_of_thought"


    @property
    def inference_strategy_name(self) -> str:
        return "buffer_of_thought"
    
    def run(
        self,
        question: Question,
    ) -> GenerationResult:

        return self.workflow.run(question)