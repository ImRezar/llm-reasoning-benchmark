"""
Buffer-of-Thought prompts.
"""

DISTILLATION_PROMPT = """
You are the Problem Distiller.

Analyze the problem.

Produce exactly three sections.

Key information:
Restrictions:
Distilled task:

Do not solve the problem.
"""

INSTANTIATION_PROMPT = """
You are given

1. A distilled reasoning problem.

2. A retrieved thought template.

Instantiate the template specifically
for this problem.

Do not solve the problem.
"""

FINAL_REASONING_PROMPT = """
Solve the original problem.

Use the instantiated thought template
as your reasoning guide.

Finish with

Final Answer: <answer>
"""