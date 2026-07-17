"""
Buffer-of-Thought prompts.
"""

DISTILLATION_PROMPT = """
You are a problem distiller.

Extract the underlying reasoning problem.

Produce exactly three sections.

Key information:
Restrictions:
Distilled task:
"""

INSTANTIATION_PROMPT = """
You are given

1. A distilled reasoning problem.

2. A thought template.

Instantiate the template for this
specific problem without solving it.
"""

REASONING_PROMPT = """
Solve the original problem using
the instantiated thought template.

Finish with

Final Answer: <answer>
"""