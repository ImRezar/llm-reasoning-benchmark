"""
Hugging Face Transformers backend.
"""

from __future__ import annotations

import torch
import time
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
        dataset: str | None = None,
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

        self.parser = (
            DefaultAnswerParser(dataset=dataset)
            if dataset is not None
            else None
        )

    @property
    def name(self) -> str:
        return self.model_name

    def generate(
        self,
        prompt: str,
        config: GenerationConfig,
    ) -> GenerationResult:
        
        if self.parser is None:
            raise RuntimeError(
                "TransformersModel.parser is not set — construct with "
                "TransformersModel(model_name, dataset=...) so answers "
                "can be parsed correctly for this dataset's format."
            )
        
        start = time.perf_counter()
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
        )
        input_token_count = inputs["input_ids"].shape[1]

        with torch.no_grad():

            outputs = self.model.generate(
                **inputs,
                max_new_tokens=config.max_new_tokens,
                do_sample=config.do_sample,
                temperature=config.temperature,
                top_p=config.top_p,
            )
            generated_ids = outputs[0]

            output_token_count = (
                generated_ids.shape[0]
                - input_token_count
            )

            if output_token_count < 0:
                output_token_count = 0

        response = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True,
        )

        parsed = self.parser.parse(response)
        end = time.perf_counter()
        return GenerationResult(
            prompt=prompt,
            response=response,
            parsed_answer=parsed,
            input_tokens=input_token_count,
            output_tokens=output_token_count,
            latency=end-start,
        )

ModelRegistry.register(
    "transformers",
    TransformersModel,
)