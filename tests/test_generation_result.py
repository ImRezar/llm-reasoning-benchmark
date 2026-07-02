from llm_reasoning_benchmark.models import GenerationResult

def test_generation_result():
    result = GenerationResult(
        prompt = "Hello",
        response = "World",
    )

    assert result.prompt == "Hello"
    assert result.response == "World"