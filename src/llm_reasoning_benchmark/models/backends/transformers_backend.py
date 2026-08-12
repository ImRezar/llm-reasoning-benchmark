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

from transformers import set_seed
import platform
import transformers
import os
from huggingface_hub import model_info

class TransformersModel(BaseModel):
    """
    Generic Hugging Face model backend.
    """

    def __init__(
        self,
        model_name: str,
        dataset: str | None = None,
        revision: str = "main",
    ) -> None:

        self.model_name = model_name

        self.revision = revision

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            revision=revision,
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            revision=revision,
        )

        self.device = (
            torch.device("cuda")
            if torch.cuda.is_available()
            else torch.device("cpu")
        )

        self.model.to(self.device)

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

        set_seed(config.random_seed)
        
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

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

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


        generated_tokens = outputs[0][input_token_count:]

        response = self.tokenizer.decode(
            generated_tokens,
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