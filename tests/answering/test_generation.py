"""Focused checks of the data contracts, retrieval and answer/training safeguards."""

import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from transformers import BatchEncoding

from northstar import training
from northstar.data import (
    TrainingExample,
    load_data,
    records_sha256,
)
from northstar.generation import (
    ABSTENTION,
    Generator,
    training_tokens,
    validate_answer,
)
from northstar.ingestion import Document, chunk_document
from northstar.retrieval import Hit
from northstar.settings import Settings
from northstar.training import train

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "text,status",
    [
        ("", "rejected"),
        ("Yes.", "rejected"),
        ("Yes [missing]", "rejected"),
        ("Yes [refunds]", "answered"),
        ("Yes [refunds] [broken", "rejected"),
        ("Uncited paragraph.\n\nYes [refunds]", "rejected"),
        ("[refunds]", "rejected"),
        (ABSTENTION + " But yes, you qualify.", "rejected"),
        (ABSTENTION, "abstained"),
        (
            "The approved material is insufficient. Escalate for manual review.",
            "abstained",
        ),
        (
            "The approved material is insufficient. Escalate for manual review. Yes [refunds]",
            "rejected",
        ),
    ],
)
def test_citation_gate(text, status):
    assert validate_answer(text, {"refunds"}, 0).status == status


def test_threshold_does_not_call_language_model():
    generator = object.__new__(Generator)
    generator.settings = Settings()
    assert generator.answer("anything", []).status == "abstained"
    assert (
        generator.answer("anything", [SimpleNamespace(score=0.39)]).reason
        == "below evidence threshold"
    )


class Tokenizer:
    def apply_chat_template(self, chat, **kwargs):
        return {"input_ids": [1, 2, 3] if len(chat) == 2 else [1, 2, 3, 4, 5]}


def test_answer_only_training_and_no_truncation():
    row = TrainingExample(
        id="x",
        question="Question",
        context="Evidence",
        answer="Reply",
        reference_ids=["source"],
    )
    tokens = training_tokens(Tokenizer(), row, 5)
    assert tokens["labels"] == [-100, -100, -100, 4, 5]
    with pytest.raises(ValueError, match="no truncation"):
        training_tokens(Tokenizer(), row, 4)


def test_training_refuses_to_overwrite(tmp_path):
    settings = Settings(artifact_dir=tmp_path)
    settings.adapter_dir.mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        train(settings, [])


@pytest.mark.parametrize("hybrid", [False, True])
def test_shared_generation_and_adapter_switch(hybrid):
    class Model:
        generation_config = SimpleNamespace(eos_token_id=2)

        def __init__(self):
            self.disabled = False
            self.calls = []

        @contextmanager
        def disable_adapter(self):
            self.disabled = True
            try:
                yield
            finally:
                self.disabled = False

        def eval(self):
            return self

        def generate(self, **kwargs):
            self.calls.append(self.disabled)
            return torch.tensor([[10, 11, 12, 2]])

    generator = object.__new__(Generator)
    generator.settings = Settings()
    generator.device = "cpu"
    generator.has_adapter = True
    generator.model = Model()
    generator.tokenizer = SimpleNamespace(
        apply_chat_template=lambda *args, **kwargs: "same prompt",
        pad_token_id=2,
        decode=lambda *args, **kwargs: "Reply [refunds]",
    )

    class Tokenizer:
        pad_token_id = 2
        apply_chat_template = generator.tokenizer.apply_chat_template
        decode = generator.tokenizer.decode

        def __call__(self, *args, **kwargs):
            return BatchEncoding({"input_ids": torch.tensor([[10, 11]])})

    generator.tokenizer = Tokenizer()
    chunk = next(chunk_document(Document("refunds", "Refunds", ("Text",), "h"), len))
    assert (
        generator.answer("Question", [Hit(chunk, 0.8)], hybrid=hybrid).status
        == "answered"
    )
    assert generator.model.calls == [not hybrid]
    assert generator.model.disabled is False


def test_adapter_rejects_mismatched_base_before_loading(tmp_path):
    settings = Settings(artifact_dir=tmp_path)
    settings.adapter_dir.mkdir()
    (settings.adapter_dir / "training.json").write_text(
        json.dumps({"settings": {"base_model": "another-model"}})
    )
    generator = object.__new__(Generator)
    generator.settings = settings
    generator.has_adapter = False
    with pytest.raises(ValueError, match="base_model"):
        generator.load_adapter()


def test_changed_system_prompt_requires_retraining(tmp_path):
    settings = Settings(artifact_dir=tmp_path)
    settings.adapter_dir.mkdir()
    (settings.adapter_dir / "training.json").write_text(
        json.dumps(
            {
                "settings": settings.model_dump(mode="json"),
                "prompt_version": "northstar-policy-v1",
                "system_sha256": "outdated",
            }
        )
    )
    generator = object.__new__(Generator)
    generator.settings = settings
    generator.has_adapter = False
    with pytest.raises(ValueError, match="system prompt"):
        generator.load_adapter()


def test_training_metadata_fingerprints_supplied_records(tmp_path, monkeypatch):
    settings = Settings(artifact_dir=tmp_path, epochs=1)
    _, original, _ = load_data(settings)
    examples = [original[0].model_copy(update={"answer": "Different reply."})]

    class LocalTokenizer(Tokenizer):
        chat_template = "test-template"

        def save_pretrained(self, path):
            pass

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, **batch):
            return SimpleNamespace(loss=self.weight.square())

        def get_nb_trainable_parameters(self):
            return 1, 2

        def save_pretrained(self, path, *, safe_serialization):
            assert safe_serialization

    monkeypatch.setattr(
        training,
        "Generator",
        lambda settings: SimpleNamespace(
            model=TinyModel(), tokenizer=LocalTokenizer(), device="cpu"
        ),
    )
    monkeypatch.setattr(training, "get_peft_model", lambda model, config: model)

    metadata = train(settings, iter(examples))
    saved = json.loads((settings.adapter_dir / "training.json").read_text())
    assert metadata == saved
    assert saved["examples"] == 1
    assert saved["training_records_sha256"] == records_sha256(examples)
    assert saved["training_records_sha256"] != records_sha256(original[:1])
    assert saved["training_records_sha256"] != records_sha256(original)
    assert records_sha256(original) != records_sha256(list(reversed(original)))
