from llm_reasoning_benchmark.experiments import ExperimentRunner

def test_bot_fallback_statistics():

    from llm_reasoning_benchmark.data.question import (
        Question,
    )
    from llm_reasoning_benchmark.models import (
        GenerationResult,
    )

    class FakeBotRunner:

        prompting_strategy_name = (
            "buffer_of_thought"
        )

        inference_strategy_name = (
            "buffer_of_thought"
        )

        model = type(
            "FakeModel",
            (),
            {"name": "fake-model"},
        )()

        def __init__(self):
            self.index = 0

        def run(self, question):

            metadata_values = [
                True,
                True,
                False,
            ]

            value = metadata_values[
                self.index
            ]

            self.index += 1

            result = GenerationResult(
                prompt="test",
                response="boxed{1}",
                parsed_answer="1",
                input_tokens=1,
                output_tokens=1,
                latency=0.01,
            )

            result.metadata = {
                "bot_used_general_fallback": value
            }

            return result

    questions = [
        Question(
            id=f"q{i}",
            question="What is 1 + 1?",
            answer="1",
            dataset="gsm8k",
            split="test",
            task="mathematical_reasoning",
        )
        for i in range(3)
    ]

    runner = ExperimentRunner(
        questions=questions,
        inference_runner=FakeBotRunner(),
    )

    result = runner.run()

    assert (
        result.metadata[
            "bot_general_fallback_count"
        ]
        == 2
    )

    assert (
        result.metadata[
            "bot_specific_retrieval_count"
        ]
        == 1
    )

    assert (
        result.metadata[
            "bot_no_template_count"
        ]
        == 0
    )

    assert (
        result.metadata[
            "bot_general_fallback_rate"
        ]
        == 2 / 3
    )