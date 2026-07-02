from llm_reasoning_benchmark.data.question import Question
from llm_reasoning_benchmark.prompting.plan_and_solve import PlanAndSolvePrompt


def test_plan_and_solve_prompt():
    q = Question(
        id="1",
        dataset="gsm8k",
        split="test",
        task="math",
        question="What is 9 + 8?",
        answer="17",
    )

    prompt = PlanAndSolvePrompt().build(q)

    assert "plan" in prompt.lower()
    assert "final answer" in prompt.lower()
    assert q.question in prompt