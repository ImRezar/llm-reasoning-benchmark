from pathlib import Path

from llm_reasoning_benchmark.data.question import (
    Question,
)

from llm_reasoning_benchmark.models import (
    GenerationConfig,
    TransformersModel,
)

from llm_reasoning_benchmark.prompting.buffer_of_thought import (
    BufferLoader,
    BufferOfThoughtWorkflow,
    TemplateRetriever,
)

from llm_reasoning_benchmark.prompting.buffer_of_thought.embeddings import (
    DummyEmbeddingBackend,
)


def test_bot_pipeline_runs():

    loader = BufferLoader(
        Path("resources/bot/Buffer.json")
    )

    templates = loader.load()

    retriever = TemplateRetriever(
        templates=templates,
        embedding_backend=DummyEmbeddingBackend(),
        similarity_threshold=0.6,
        top_k=1,
    )

    model = TransformersModel(
        model_name="sshleifer/tiny-gpt2",
    )

    workflow = BufferOfThoughtWorkflow(
        model=model,
        config=GenerationConfig(
            max_new_tokens=16,
            temperature=0.0,
            do_sample=False,
        ),
        retriever=retriever,
    )

    question = Question(
    id="test-1",
    question="What is 2 + 2?",
    answer="4",
    dataset="gsm8k",
    split="test",
    task="math",
    )

    result = workflow.run(question)

    assert result is not None
    assert result.prompt is not None
    assert isinstance(result.response, str)

    assert result.metadata["bot_distillation"] is not None

    assert result.metadata["bot_template"] is None

    assert result.metadata["bot_similarity"] is None

    assert result.metadata["bot_instantiation"] == ""