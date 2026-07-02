from llm_reasoning_benchmark.data.question import Question
from llm_reasoning_benchmark.prompting.cot import ChainOfThoughtPrompt


def test_cot_prompt():
    q = Question(
        id="1",
        dataset="gsm8k",
        split="test",
        task="math",
        question="What is 10 + 15?",
        answer="25",
    )

    prompt = ChainOfThoughtPrompt().build(q)

    assert "step by step" in prompt.lower()
    assert q.question in prompt