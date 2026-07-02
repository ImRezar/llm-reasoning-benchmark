from llm_reasoning_benchmark.data.question import Question
from llm_reasoning_benchmark.prompting.direct import DirectPrompt

def test_direct_prompt():
    question = Question(
        id = "1",
        dataset = "gsm8k",
        split = "test",
        task = "math",
        question = "2 + 2?",
        answer = "4",
    )

    prompt = DirectPrompt().build(question)

    assert "2 + 2?" in prompt
    assert "Provide only the final answer." in prompt 
