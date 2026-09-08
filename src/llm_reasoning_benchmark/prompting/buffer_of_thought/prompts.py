"""
Buffer-of-Thought prompts.
"""

DISTILLATION_PROMPT = """
You are an expert at distilling problems down to their essential
  components. Given the task below, produce exactly three labeled
  sections, in exactly this format (keep each label on its own line):

Key variables and parameters: <the core variables/parameters involved>
Objective and constraints: <the objective and any constraints>
Generalized restatement: <see rules below>

Rules for "Generalized restatement":

1. Write it as a single continuous sentence, on the same line as the
   label. Do not start a new line right after the label, and do not
   begin the sentence with a short colon-terminated phrase followed
   by a line break -- write it as one unbroken sentence from start
   to finish.

2. State, in your own words based only on THIS problem, what kind of
   task it is and what specific operation, relationship, or property
   must be identified or computed to solve it. Base this entirely on
   what this problem actually asks and requires -- do not reuse
   wording, phrasing, or terminology from these instructions
   themselves, and do not default to a term you have used for a
   previous problem if it does not genuinely fit this one.

3. Do not restate this problem's specific numbers, named entities, or
   facts -- the restatement must generalize to any other problem
   requiring the same kind of reasoning, regardless of its concrete
   values.

4. Do not open with a fixed phrase such as "Applies to problems
   that..." or "This is a problem involving...". Every restatement
   you write should read differently from the others, because
   different problems require different reasoning -- if your last
   several restatements have started the same way, that is a sign
   you are defaulting to a fixed phrase instead of describing this
   specific problem.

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
