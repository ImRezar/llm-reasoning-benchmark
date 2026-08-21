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

from transformers import BitsAndBytesConfig 

from transformers import set_seed
import platform
import transformers
import os
from huggingface_hub import model_info
import logging
import gc

class TransformersModel(BaseModel):
    """
    Generic Hugging Face model backend.
    """

    def __init__(
        self,
        model_name: str,
        dataset: str | None = None,
        revision: str = "main",
        cleanup_every_n_calls: int = 20
    ) -> None:

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        self.model_name = model_name
        self.revision = revision

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            revision=revision,
        )

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            revision=revision,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )

        # device_map="auto" places the model itself; self.device now needs
        # to reflect where its parameters actually live, for correctly
        # placing input tensors. Do NOT call self.model.to(self.device)
        # after this -- calling .to() again on an accelerate-dispatched,
        # quantized model is redundant at best, and can error.
        self.device = next(self.model.parameters()).device

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.parser = (
            DefaultAnswerParser(dataset=dataset)
            if dataset is not None
            else None
        )

        self._generate_call_count = 0
        self._cleanup_every_n_calls = 20 # new constructor param, default 20

    @property
    def name(self) -> str:
        return self.model_name

    def _build_model_inputs(
        self,
        prompt: str,
        config: GenerationConfig
    ) -> tuple[dict, bool]:
        """
        Build model inputs from the raw strategy-built prompt,
        wrapping it in the model's chat template when one is
        available.

        Without this, an instruction-tuned model is fed raw,
        unformatted text -- input it was never trained on -- and has
        no reliable learned signal for when a response is "done".
        Generation can then run to max_new_tokens with the model
        repeating its already-stated answer indefinitely (the "####
        D" / "The final answer is: Unknown" repeating-until-max-
        tokens behavior observed during development testing).

        Uses apply_chat_template's own tokenize=True / return_dict=True
        path, rather than tokenize=False followed by a separate
        self.tokenizer(...) call, specifically to avoid double-
        inserting special tokens (e.g. a duplicate BOS) -- a known
        pitfall of manually re-tokenizing an already-templated string.

        Falls back to plain tokenization of the raw prompt if the
        tokenizer has no chat template configured (apply_chat_template
        raises in that case) -- e.g. a base, non-instruct model.
        """

        if getattr(self.tokenizer, "chat_template", None) is None:
            return (
                self.tokenizer(
                    prompt,
                    return_tensors="pt",
                ),
                False,
            )

        messages = [
            {"role": "user", "content": prompt},
        ]

        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            enable_thinking=config.enable_thinking
        )

        return inputs, True

    def generate(
        self,
        prompt: str,
        config: GenerationConfig,
    ) -> GenerationResult:

        set_seed(config.random_seed)

        if self.parser is None:
            raise RuntimeError(
                "TransformersModel.parser is not set — construct with "
                "TransformersModel(model_name, dataset=...) so answers "
                "can be parsed correctly for this dataset's format."
            )

        start = time.perf_counter()

        inputs, used_chat_template = self._build_model_inputs(prompt, config)

        formatted_prompt_text = self.tokenizer.decode(
            inputs["input_ids"][0],
            skip_special_tokens=False,
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        input_token_count = inputs["input_ids"].shape[1]

        with torch.inference_mode():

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


        generated_tokens = outputs[0][input_token_count:]

        response = self.tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True,
        )

        parsed = self.parser.parse(response)

        end = time.perf_counter()

        # Reliable truncation signal, independent of text-level
        # guessing: generate() only produces fewer than
        # max_new_tokens output tokens if it stopped early via a
        # recognized eos_token_id. Hitting the cap exactly means
        # generation was cut off regardless of whether the model had
        # already stated its answer. Note this flag is only
        # meaningful once the chat template above is actually being
        # applied (used_chat_template=True) -- without it, EOS may
        # never fire correctly and this would be True for nearly
        # every example, telling you nothing.
        truncated = (
            output_token_count >= config.max_new_tokens
        )

        result = GenerationResult(
            prompt=formatted_prompt_text,
            response=response,
            parsed_answer=parsed,
            input_tokens=input_token_count,
            output_tokens=output_token_count,
            latency=end-start,
        )

        result.metadata = result.metadata or {}
        result.metadata["raw_prompt"] = prompt
        result.metadata["chat_template_applied"] = (
            used_chat_template
        )
        result.metadata["truncated"] = truncated

        self._generate_call_count += 1
        if self._generate_call_count % self._cleanup_every_n_calls == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return result

    @property
    def metadata(self) -> dict[str, object]:
        """
        Return model and runtime metadata for reproducibility.
        """

        parameter = next(
            self.model.parameters(),
            None,
        )

        device_map = getattr(
            self.model,
            "hf_device_map",
            None,
        )

        resolved_revision = getattr(
            self.model.config,
            "_commit_hash",
            None,
        )

        if resolved_revision is None:
            try:
                resolved_revision = model_info(
                    self.model_name,
                    revision=self.revision,
                ).sha
            except Exception:
                resolved_revision = None

        if parameter is not None:
            device = str(parameter.device)
            dtype = str(parameter.dtype)
        else:
            device = "unknown"
            dtype = "unknown"

        cuda_available = torch.cuda.is_available()

        metadata = {
            "model_name": self.model_name,
            "model_revision_requested": self.revision,
            "model_revision_resolved": resolved_revision,

            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "device": device,
            "device_map": device_map,
            "dtype": dtype,
            "cuda_available": cuda_available,
            "cuda_version": torch.version.cuda,
            "cuda_device_capability": (
                torch.cuda.get_device_capability(0)
                if cuda_available
                else None
            ),
            "gpu_name": (
                torch.cuda.get_device_name(0)
                if cuda_available
                else None
            ),

            "tokenizer_name": getattr(
                self.tokenizer,
                "name_or_path",
                None,
            ),
            "tokenizer_revision": getattr(
                self.tokenizer,
                "_commit_hash",
                None,
            ),
            "tokenizer_class": self.tokenizer.__class__.__name__,
            "tokenizer_has_chat_template": (
                getattr(self.tokenizer, "chat_template", None)
                is not None
            ),

            "model_architecture": self.model.__class__.__name__,
            "model_config_class": self.model.config.__class__.__name__,
            "model_config": self.model.config.to_dict(),
            "device": device,
            "device_map": device_map,
            "gpu_count": torch.cuda.device_count(),
            "cpu_count": os.cpu_count(),

            "torch_deterministic": (
                torch.are_deterministic_algorithms_enabled()
            ),
            "cudnn_deterministic": (
                torch.backends.cudnn.deterministic
            ),
            "cudnn_benchmark": (
                torch.backends.cudnn.benchmark
            ),

        }

        return metadata

ModelRegistry.register(
    "transformers",
    TransformersModel,
)
