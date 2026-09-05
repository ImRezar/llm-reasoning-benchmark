""""
Prompting Strategies
"""

from .base import PromptStrategy
from .direct import DirectPrompt
from .chain_of_thought import ChainOfThoughtPrompt
from .cod import ChainOfDraftPrompt
from .plan_and_solve import PlanAndSolvePrompt

__all__=[
    "PromptStrategy",
    "DirectPrompt",
    "ChainOfThoughtPrompt",
    "ChainOfDraftPrompt",
    "PlanAndSolvePrompt",
]