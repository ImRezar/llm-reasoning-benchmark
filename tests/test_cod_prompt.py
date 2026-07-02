from llm_reasoning_benchmark.data.question import Question
from llm_reasoning_benchmark.prompting.cod import ChainOfDraftPrompt

def test_cod_prompt():
    q = Question(
        id="1",
        dataset="gsm8k",
        split="test",
        task="math",
        question="What is 10 + 15?",
        answer="25",
    )

    prompt = ChainOfDraftPrompt().build(q)

    assert "short draft" in prompt.lower()
    assert q.question in prompt