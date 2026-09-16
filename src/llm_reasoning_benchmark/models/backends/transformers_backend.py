"""
Hugging Face Transformers backend.
"""

from __future__ import annotations

import torch
import time
from dataclasses import replace
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig as HFGenerationConfig,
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

logger = logging.getLogger(__name__)


class TransformersModel(BaseModel):
    """
    Generic Hugging Face model backend.
    """

    def __init__(
        self,
        model_name: str,
        dataset: str | None = None,
        revision: str = "main",
        cleanup_every_n_calls: int = 20,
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

        if torch.cuda.is_available():
            # Reset peak-memory tracking here so max_memory_allocated()
            # reported later reflects THIS model instance's peak usage,
            # not a stale peak carried over from a previously loaded
            # model in the same Colab session.
            torch.cuda.reset_peak_memory_stats()

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.parser = (
            DefaultAnswerParser(dataset=dataset)
            if dataset is not None
            else None
        )

        self._generate_call_count = 0
        # BUG FIX: this was previously hardcoded to 20 regardless of
        # what was passed to the constructor, silently ignoring the
        # cleanup_every_n_calls argument.
        self._cleanup_every_n_calls = cleanup_every_n_calls

    @property
    def name(self) -> str:
        return self.model_name

    def _build_model_inputs(
        self,
        prompt: str,
        config: GenerationConfig,
    ) -> tuple[dict, bool]:
        """
        Tokenize the raw strategy-built prompt, wrapping it in the
        model's chat template when one is available.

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

        Returns CPU tensors -- device placement happens once in
        _prepare_generation_context, not here, since this method may
        be called independently of that in the future.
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
            enable_thinking=config.enable_thinking,
        )

        return inputs, True

    def _prepare_generation_context(
        self,
        prompt: str,
        config: GenerationConfig,
    ) -> tuple[dict, str, bool]:
        """
        Tokenize once and move to device once. Shared by both
        generate() (one sample) and generate_many() (N samples) --
        the latter reuses this single tokenization across every
        self-consistency sample, since only the sampling draw differs
        between them, not the input. Without this, N samples meant
        re-tokenizing and re-applying the chat template N times for
        text that never changes.
        """

        inputs, used_chat_template = self._build_model_inputs(
            prompt,
            config,
        )

        # Decode BEFORE moving to GPU -- decoding from a GPU tensor
        # would force an unnecessary GPU->CPU sync just to read text
        # that was already available on CPU a moment earlier.
        formatted_prompt_text = self.tokenizer.decode(
            inputs["input_ids"][0],
            skip_special_tokens=False,
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        return inputs, formatted_prompt_text, used_chat_template

    def _maybe_cleanup(self) -> None:
        """
        Periodic (not per-call) GPU memory cleanup and logging.

        gc.collect() runs before empty_cache() deliberately:
        empty_cache() only releases blocks PyTorch's allocator already
        considers unreferenced -- if a lingering Python reference still
        exists anywhere (easy to happen in a Colab notebook via
        Out[]/_ history), empty_cache() can't touch it until gc.collect()
        clears that reference first. Not called every single generate()
        call -- a CUDA sync isn't free, and doing this per-question
        across tens of thousands of calls would add up.
        """

        self._generate_call_count += 1

        if self._generate_call_count % self._cleanup_every_n_calls != 0:
            return

        gc.collect()

        if not torch.cuda.is_available():
            return

        torch.cuda.empty_cache()

        logger.info(
            "[%s] calls=%d allocated=%.2fGB max_allocated=%.2fGB",
            self.model_name,
            self._generate_call_count,
            torch.cuda.memory_allocated() / 1e9,
            torch.cuda.max_memory_allocated() / 1e9,
        )

    def _generate_from_inputs(
        self,
        inputs: dict,
        formatted_prompt_text: str,
        raw_prompt: str,
        used_chat_template: bool,
        config: GenerationConfig,
    ) -> GenerationResult:
        """
        Run one generation from already-tokenized, already-on-device
        inputs. Shared core used by both generate() (single call) and
        generate_many() (N calls reusing the same tokenized inputs
        with different seeds/sampling draws).
        """

        if self.parser is None:
            raise RuntimeError(
                "TransformersModel.parser is not set — construct with "
                "TransformersModel(model_name, dataset=...) so answers "
                "can be parsed correctly for this dataset's format."
            )

        set_seed(config.random_seed)

        start = time.perf_counter()

        input_token_count = inputs["input_ids"].shape[1]

        with torch.inference_mode():
            hf_generation_config = HFGenerationConfig.from_model_config(
                self.model.config
            )

            hf_generation_config.max_new_tokens = config.max_new_tokens
            hf_generation_config.do_sample = config.do_sample
            hf_generation_config.pad_token_id = self.tokenizer.pad_token_id
            if config.top_k is not None:
                hf_generation_config.top_k = config.top_k

            if config.do_sample:
                hf_generation_config.temperature = config.temperature
                hf_generation_config.top_p = config.top_p
            else:
                # temperature and top_p are irrelevant when sampling is disabled.
                # Keep them at Transformers' neutral defaults so GenerationConfig
                # validation does not emit "invalid generation flags" warnings.
                hf_generation_config.temperature = 1.0
                hf_generation_config.top_p = 1.0

            outputs = self.model.generate(
                **inputs,
                generation_config=hf_generation_config,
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
            latency=end - start,
        )

        result.metadata = result.metadata or {}
        result.metadata["raw_prompt"] = raw_prompt
        result.metadata["chat_template_applied"] = (
            used_chat_template
        )
        result.metadata["truncated"] = truncated

        self._maybe_cleanup()

        return result

    def generate(
        self,
        prompt: str,
        config: GenerationConfig,
    ) -> GenerationResult:

        inputs, formatted_prompt_text, used_chat_template = (
            self._prepare_generation_context(
                prompt,
                config,
            )
        )

        return self._generate_from_inputs(
            inputs,
            formatted_prompt_text,
            prompt,
            used_chat_template,
            config,
        )

    def generate_many(
        self,
        prompt: str,
        config: GenerationConfig,
    ) -> list[GenerationResult]:
        """
        Overrides BaseModel's default generate_many(), which calls
        self.generate() num_samples times -- correct, but re-tokenizes
        and re-applies the chat template on every one of those calls
        even though the prompt never changes between samples, only
        the sampling draw does. This tokenizes ONCE and reuses the
        same on-device input tensors across all num_samples calls to
        _generate_from_inputs, each with its own varied random_seed
        (config.random_seed + i) so samples remain independent draws
        rather than N identical copies -- see self_consistency.py.

        Reusing the same input tensors across multiple independent
        model.generate() calls is safe: generate() does not mutate
        its input_ids/attention_mask in place.
        """

        inputs, formatted_prompt_text, used_chat_template = (
            self._prepare_generation_context(
                prompt,
                config,
            )
        )

        return [
            self._generate_from_inputs(
                inputs,
                formatted_prompt_text,
                prompt,
                used_chat_template,
                replace(config, random_seed=config.random_seed + i),
            )
            for i in range(config.num_samples)
        ]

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
            "cuda_memory_allocated_bytes": (
                torch.cuda.memory_allocated()
                if cuda_available
                else None
            ),
            "cuda_max_memory_allocated_bytes": (
                torch.cuda.max_memory_allocated()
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
