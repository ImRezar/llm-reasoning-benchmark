""""
Prompting Strategies
"""

from .base import PromptStrategy
from .direct import DirectPrompt
from .cot import ChainOfThoughtPrompt
from .cod import ChainOfDraftPrompt

__all__=[
    "PromptStrategy",
    "DirectPrompt",
    "ChainOfThoughtPrompt",
    "ChainOfDraftPrompt",
]