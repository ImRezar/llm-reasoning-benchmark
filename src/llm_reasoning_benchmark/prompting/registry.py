"""
Prompt strategy registry.
"""

from .direct import DirectPrompt
from .chain_of_thought import ChainOfThoughtPrompt
from .cod import ChainOfDraftPrompt
from .plan_and_solve import PlanAndSolvePrompt

PROMPT_REGISTRY = {
    "direct": DirectPrompt(),
    "chain_of_thought": ChainOfThoughtPrompt(),
    "plan_and_solve": PlanAndSolvePrompt(),
    "chain_of_draft": ChainOfDraftPrompt(),
}