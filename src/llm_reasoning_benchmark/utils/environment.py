import platform
import sys

import accelerate
import datasets
import huggingface_hub
import numpy
import torch
import transformers


def collect_environment_metadata() -> dict[str, object]:
    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),

        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "huggingface_hub_version": huggingface_hub.__version__,
        "accelerate_version": accelerate.__version__,
        "datasets_version": datasets.__version__,
        "numpy_version": numpy.__version__,
    }