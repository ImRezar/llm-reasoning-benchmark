"""
Buffer-of-Thought prompts.
"""

DISTILLATION_PROMPT = """
You are an expert at distilling problems down to their essential
  components. Given the task below, produce exactly three labeled
  sections, in exactly this format (keep each label on its own line):

Key variables and parameters: <the core variables/parameters involved>
Objective and constraints: <the objective and any constraints>
Generalized restatement: <a short, general, 1-2 sentence abstracted
  restatement of the TYPE of problem this is, phrased the way a
  reusable strategy description would be written, e.g. "Applies to
  problems that ..." -- this line will be compared against a library
  of short strategy descriptions, so keep it similarly short and
  general, not a restatement of this specific problem's numbers or
  facts>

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
