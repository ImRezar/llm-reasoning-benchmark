"""
Buffer-of-Thought prompts.
"""

DISTILLATION_PROMPT = """
You are an expert at distilling problems down to their essential
  components. Given the task below, produce exactly three labeled
  sections, in exactly this format (keep each label on its own line):

Key variables and parameters: <the core variables/parameters involved>
Objective and constraints: <the objective and any constraints>
Generalized restatement: <a 2-3 sentence abstracted restatement of
  the TYPE of problem this is, written so it can be matched against a
  library of other strategy descriptions>

For "Generalized restatement", follow these rules:

1. Lead with the specific mathematical concept, operation, or
   technique this problem requires (e.g. "factorial ratio
   simplification", "modular exponentiation", "the rational root
   theorem", "case-based combinatorial enumeration", "a system
   derived from Vieta's formulas") -- not a generic phrase like
   "arithmetic operations" or "a mathematical problem". A precise
   technique name is more useful here than a vague phrase that sounds
   correct.

2. Describe the structural pattern of what is being solved for (e.g.
   "counting how many integers in a range satisfy a divisibility
   condition", "finding an unknown coefficient given a relationship
   between a polynomial's roots", "simplifying a trigonometric sum
   using multiple-angle identities").

3. Do NOT restate this problem's specific numbers, named entities, or
   facts (e.g. do not say "for n=15" or "given x^3+8x^2-4x+c=0") --
   the restatement must generalize to any other problem using the
   same technique, regardless of its concrete values.

4. Do NOT open with a fixed template phrase like "Applies to problems
   that..." or "This is a problem involving...". Start directly with
   the technique or concept name. Filler phrasing wastes the limited
   space you have to be specific, and makes otherwise-different
   problems look identical to a retrieval system.

Example -- BAD (too generic, would falsely match many unrelated
problems): "Applies to problems that involve factorials and basic
arithmetic operations."
Example -- GOOD (same problem, correctly specific): "Factorial ratio
simplification: evaluate a numeric expression containing a product
or quotient of factorials by computing each factorial and reducing
the resulting fraction."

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
