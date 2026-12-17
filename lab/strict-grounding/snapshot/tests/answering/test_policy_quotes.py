"""Policy grounding tests use synthetic examples, not benchmark answers."""

from types import SimpleNamespace

import pytest

from northstar.generation import Answer, Generator, validate_policy_quotes
from northstar.settings import Settings

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "reply,status",
    [
        ("Logs must not contain secrets. [logging]", "answered"),
        ("Logs may contain secrets. [logging]", "rejected"),
        ("Logs must contain secrets. [logging]", "rejected"),
        ("Keep the label. [logging]", "rejected"),
        ("If a package is damaged, keep the label. [logging]", "answered"),
        ("A missing label costs five dollars. [logging]", "rejected"),
        ("Logs must not contain secrets. [shipping]", "rejected"),
        ("Logs must not contain secrets. More advice. [logging]", "rejected"),
    ],
)
def test_only_complete_sentences_from_the_cited_source_pass(reply, status):
    hits = [
        SimpleNamespace(
            chunk=SimpleNamespace(
                document_id="logging",
                text="Logs must not contain secrets.\nIf a package is damaged, keep the label.",
            )
        ),
        SimpleNamespace(
            chunk=SimpleNamespace(document_id="shipping", text="Delivery takes a week.")
        ),
    ]
    answer = validate_policy_quotes(Answer("answered", reply, reply, 0), hits)
    assert answer.status == status
    assert answer.raw == reply
    if status == "rejected":
        assert not answer.text


@pytest.mark.parametrize("status", ["abstained", "rejected"])
def test_does_not_change_existing_decisions(status):
    answer = Answer(status, "", "", 0)
    assert validate_policy_quotes(answer, []) is answer


def test_low_scoring_passages_cannot_influence_generation():
    generator = object.__new__(Generator)
    generator.settings = Settings()
    generator.has_adapter = False
    relevant = SimpleNamespace(
        score=0.9,
        chunk=SimpleNamespace(
            document_id="logging", text="Logs must not contain secrets."
        ),
    )
    weak = SimpleNamespace(
        score=0.5,
        chunk=SimpleNamespace(document_id="shipping", text="Delivery takes a week."),
    )
    seen = []

    def prepare(question, hits):
        seen.extend(hits)
        return {}

    generator._prepare_inputs = prepare
    generator._generate_reply = lambda inputs, hybrid: (
        "Logs must not contain secrets. [logging]",
        True,
    )
    answer = generator.answer("Can logs contain secrets?", [relevant, weak])
    assert answer.status == "answered"
    assert seen == [relevant]
