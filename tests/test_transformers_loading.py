from llm_reasoning_benchmark.models.backends import (
    transformers_backend,
)


def test_revision_is_passed_to_tokenizer_and_model(
    monkeypatch,
):
    tokenizer_calls = []
    model_calls = []

    class FakeTokenizer:
        pad_token = "<pad>"
        eos_token = "</s>"

    class FakeModel:
        pass

    def fake_tokenizer_from_pretrained(
        model_name,
        revision=None,
    ):
        tokenizer_calls.append(
            (model_name, revision)
        )
        return FakeTokenizer()

    def fake_model_from_pretrained(
        model_name,
        revision=None,
    ):
        model_calls.append(
            (model_name, revision)
        )
        return FakeModel()

    monkeypatch.setattr(
        transformers_backend.AutoTokenizer,
        "from_pretrained",
        fake_tokenizer_from_pretrained,
    )

    monkeypatch.setattr(
        transformers_backend.AutoModelForCausalLM,
        "from_pretrained",
        fake_model_from_pretrained,
    )

    monkeypatch.setattr(
        transformers_backend,
        "DefaultAnswerParser",
        lambda dataset: object(),
    )

    TransformersModel = (
        transformers_backend.TransformersModel
    )

    TransformersModel(
        "fake/model",
        dataset="fake",
        revision="abc123",
    )

    assert tokenizer_calls == [
        ("fake/model", "abc123")
    ]

    assert model_calls == [
        ("fake/model", "abc123")
    ]