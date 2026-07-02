"""
Prompt strategy registry.
"""

from .direct import DirectPrompt
from .cot import ChainOfThoughtPrompt
from .cod import ChainOfDraftPrompt
from .plan_and_solve import PlanAndSolvePrompt

PROMPT_REGISTRY = {
    "direct": DirectPrompt,
    "cot": ChainOfThoughtPrompt,
    "cod": ChainOfDraftPrompt,
    "plan_and_solve": PlanAndSolvePrompt,
}