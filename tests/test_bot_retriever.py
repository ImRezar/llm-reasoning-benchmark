from llm_reasoning_benchmark.prompting.buffer_of_thought.embeddings import (
    DummyEmbeddingBackend,
)

from llm_reasoning_benchmark.prompting.buffer_of_thought.retriever import (
    TemplateRetriever,
)

from llm_reasoning_benchmark.prompting.buffer_of_thought.thought_template import (
    ThoughtTemplate,
)


def test_empty_buffer():

    retriever = TemplateRetriever(
        templates=[],
        embedding_backend=DummyEmbeddingBackend(),
    )

    assert retriever.retrieve(
        "test"
    ) == []


def test_top_k():

    templates = [

        ThoughtTemplate(
            description="Math",
            category="math",
            template="A",
        ),

        ThoughtTemplate(
            description="Logic",
            category="logic",
            template="B",
        ),

    ]

    retriever = TemplateRetriever(
        templates=templates,
        embedding_backend=DummyEmbeddingBackend(),
        similarity_threshold=0.0,
        top_k=1,
    )

    results = retriever.retrieve(
        "Math"
    )

    assert len(results) == 1