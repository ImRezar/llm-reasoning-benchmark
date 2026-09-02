from src.llm_reasoning_benchmark.prompting.buffer_of_thought import retriever
from src.llm_reasoning_benchmark.prompting.buffer_of_thought import _extract_retrieval_query

def test_retrieval_query_extracts_generalized_restatement():
    text = """
    **Core Variables and Parameters:**

    - x = 10

    **Generalized Restatement:**

    - This is a rate problem.

    **Objective and Constraints:**

    - Find the final amount.
    """

    query, found = _extract_retrieval_query(text)

    assert found is True
    assert query == "- This is a rate problem."

def test_fallback_selection_is_dataset_deterministic():
    results = retriever.retrieve(
        distilled_problem="unrelated abstract query",
        secondary_query="unrelated original question",
        dataset="gsm_plus",
    )

    assert len(results) == 1
    assert (
        results[0][0].category
        == "general_fallback.programming_based"
    )
    assert (
        results[0][0].is_general
        is True
    )
    assert results[0][1] is None