"""Validate the supplied data without rewriting it or mixing evaluation into training."""

import json
import re
from hashlib import sha256
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .ingestion import load_documents
from .settings import Settings

CITATION = re.compile(r"\[([^\[\]\n]+)\]")
NonEmpty = Annotated[str, Field(min_length=1)]


class Record(BaseModel):
    """Base schema for an identified support question."""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    id: str = Field(min_length=1)
    question: str = Field(min_length=1)


class TrainingExample(Record):
    """Policy evidence and target reply used for adapter training."""

    context: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    reference_ids: list[NonEmpty] = Field(min_length=1)


class EvaluationCase(Record):
    """Held-out question, expected evidence, and scoring criteria."""

    expected_sources: list[NonEmpty]
    required_terms: list[NonEmpty]
    forbidden_terms: list[NonEmpty]
    should_abstain: bool

    @model_validator(mode="after")
    def consistent_expectation(self):
        """Require source IDs for answerable cases and none for abstentions."""
        if self.should_abstain == bool(self.expected_sources):
            raise ValueError(
                "Supported cases need sources; unsupported cases must have none"
            )
        return self


def records_sha256(records) -> str:
    """Hash validated record content in run order, independent of file formatting."""
    payload = json.dumps(
        [record.model_dump(mode="json") for record in records],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return sha256(payload.encode("utf-8")).hexdigest()


def validate_unique(records):
    """Reject duplicate IDs and blank or duplicated questions within a split."""
    ids = [row.id for row in records]
    questions = [" ".join(row.question.split()).casefold() for row in records]
    if (
        not records
        or len(ids) != len(set(ids))
        or "" in questions
        or len(questions) != len(set(questions))
    ):
        raise ValueError("Empty data, duplicate IDs, or blank/duplicate questions")


def load_data(settings: Settings):
    """Load and validate policy documents, training examples, and evaluation cases."""
    documents = load_documents(settings.data_dir / "knowledge_base")
    training = [
        TrainingExample.model_validate(json.loads(line))
        for line in (settings.data_dir / "training/instruction_examples.jsonl")
        .read_text()
        .splitlines()
        if line.strip()
    ]
    cases = [
        EvaluationCase.model_validate(row)
        for row in json.loads((settings.data_dir / "evaluation/cases.json").read_text())
    ]
    validate_unique(training)
    validate_unique(cases)
    if {r.id for r in training} & {r.id for r in cases} or {
        " ".join(r.question.split()).casefold() for r in training
    } & {" ".join(r.question.split()).casefold() for r in cases}:
        raise ValueError("Training and evaluation overlap")
    sources = {doc.document_id for doc in documents}
    for row in training:
        declared = set(row.reference_ids)
        if not declared <= sources or set(CITATION.findall(row.context)) != declared:
            raise ValueError(f"{row.id}: unknown or inconsistent context sources")
        if not set(CITATION.findall(row.answer)) <= declared:
            raise ValueError(f"{row.id}: answer cites an undeclared source")
    for case in cases:
        if not set(case.expected_sources) <= sources:
            raise ValueError(f"{case.id}: unknown expected source")
    return documents, training, cases
