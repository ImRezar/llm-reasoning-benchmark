from llm_reasoning_benchmark.data import Question

def test_question_creation():
    question = Question(
        id="1",
        dataset="gsm8k",
        split = "train",
        task = "math",
        question="What is 2 + 2?",
        answer=4,
        #metadata={"difficulty": "easy"},
        #split="train"
    )
    
    assert question.id == "1"
    assert question.dataset == "gsm8k"
    #assert question.task == "test_task"
    #assert question.question == "What is 2 + 2?"
    assert question.answer == 4
    assert question.metadata == {}
    #assert question.split == "train"