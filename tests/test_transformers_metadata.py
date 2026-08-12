import torch

from llm_reasoning_benchmark.models.backends.transformers_backend import (
    TransformersModel,
)


class FakeConfig:

    _commit_hash = "abc123"

    def to_dict(self):
        return {
            "model_type": "fake",
            "hidden_size": 128,
        }


class FakeModel:

    def __init__(self):
        self.config = FakeConfig()
        self.hf_device_map = {
            "": "cpu",
        }

    def parameters(self):
        parameter = torch.nn.Parameter(
            torch.zeros(1)
        )

        yield parameter


def test_transformers_metadata_contains_reproducibility_fields():
    model = TransformersModel.__new__(
        TransformersModel
    )

    model.model_name = "fake/model"
    model.model = FakeModel()

    metadata = model.metadata

    assert metadata["model_name"] == "fake/model"
    assert metadata["model_revision"] == "abc123"

    assert "torch_version" in metadata
    assert "transformers_version" in metadata
    assert "python_version" in metadata
    assert "platform" in metadata

    assert "device" in metadata
    assert "dtype" in metadata
    assert "device_map" in metadata

    assert "model_architecture" in metadata
    assert "model_config_class" in metadata
    assert "model_config" in metadata

    assert "cuda_available" in metadata
    assert "cuda_version" in metadata
    assert "gpu_name" in metadata
    assert "gpu_count" in metadata

    assert "cpu_count" in metadata