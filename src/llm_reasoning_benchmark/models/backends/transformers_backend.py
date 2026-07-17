"""
Hugging Face Transformers backend.
"""

from __future__ import annotations

import torch

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)

from ..registry import ModelRegistry
from ..generation_config import GenerationConfig
from ..generation_result import GenerationResult
from ..interface import BaseModel
from ...parsing import DefaultAnswerParser


class TransformersModel(BaseModel):
    """
    Generic Hugging Face model backend.
    """

    def __init__(
        self,
        model_name: str,
    ) -> None:

        self.model_name = model_name

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.parser = DefaultAnswerParser()

    @property
    def name(self) -> str:
        return self.model_name

    def generate(
        self,
        prompt: str,
        config: GenerationConfig,
    ) -> GenerationResult:

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
        )

        with torch.no_grad():

            outputs = self.model.generate(
                **inputs,
                max_new_tokens=config.max_new_tokens,
                do_sample=config.do_sample,
                temperature=config.temperature,
                top_p=config.top_p,
            )

        response = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True,
        )

        parsed = self.parser.parse(response)

        return GenerationResult(
            prompt=prompt,
            response=response,
            parsed_answer=parsed,
        )

ModelRegistry.register(
    "transformers",
    TransformersModel,
)