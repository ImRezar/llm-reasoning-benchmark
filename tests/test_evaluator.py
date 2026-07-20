from llm_reasoning_benchmark.data import Question
from llm_reasoning_benchmark.evaluation import Evaluator
from llm_reasoning_benchmark.experiments import (
    ExperimentExample,
    ExperimentResult,
)
from llm_reasoning_benchmark.models import GenerationResult


def build_result():

    result = ExperimentResult(
        dataset="gsm8k",
        split="test",
        model="dummy",
        backend="dummy",
        prompting_strategy="direct",
        inference_strategy="single",
    )

    examples = [
        ("2", "2"),
        ("5", "7"),
        ("9", "9"),
    ]

    for i, (gold, pred) in enumerate(examples):

        question = Question(
            id=str(i),
            dataset="gsm8k",
            split="test",
            task="math",
            question="dummy",
            answer=gold,
        )

        generation = GenerationResult(
            prompt="",
            response="",
            parsed_answer=pred,
        )

        result.add(
            ExperimentExample(
                question=question,
                generation=generation,
            )
        )

    result.runtime_seconds = 6.0

    return result


def test_evaluator():

    evaluator = Evaluator()

    evaluation = evaluator.evaluate(
        build_result()
    )

    assert evaluation.num_examples == 3

    assert evaluation.num_correct == 2

    assert evaluation.num_incorrect == 1

    assert evaluation.accuracy == 2 / 3

    assert evaluation.exact_match == 2 / 3

    assert evaluation.average_latency == 2.0

    assert evaluation.total_input_tokens >= 0

    assert evaluation.total_output_tokens >= 0

    assert evaluation.mean_output_tokens >= 0

    assert evaluation.median_output_tokens >= 0

    assert evaluation.f1 >= 0.0

    assert evaluation.accuracy_per_second >= 0.0

    assert evaluation.output_tokens_per_correct_answer >= 0.0

    assert evaluation.pass_at_k == 1.0