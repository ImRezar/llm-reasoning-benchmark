"""
Buffer-of-Thought prompts.
"""

DISTILLATION_PROMPT = """
You are an expert at distilling problems down to their essential
  components. Given the task below, extract: (1) the core variables
  and parameters involved, (2) the objective and any constraints, and
  (3) a generalized, abstracted restatement of the problem suitable
  for matching against a library of solution strategies.

Do not solve the problem.
"""

INSTANTIATION_PROMPT = """
You are given

1. A distilled reasoning problem.

2. A retrieved thought template.

Instantiate the template specifically for this problem.

Preserve the problem's facts, entities, quantities, relations,
constraints, and requested goal exactly. Do not invent facts,
reverse implications, change quantities, or introduce conclusions
that are not supported by the problem.

Do not solve the problem.
"""

# FINAL_REASONING_PROMPT removed: the final-reasoning stage now loads
# an answer-type-aware template (templates/buffer_of_thought_final/
# {numeric,multiple_choice,yes_no,true_false_unknown}.txt) via
# workflow.py, matching how the other four prompting strategies
# select their template. Distillation and instantiation stay as
# single constants above since neither depends on answer format --
# only the final stage needs to end in a dataset-appropriate,
# parseable answer.
