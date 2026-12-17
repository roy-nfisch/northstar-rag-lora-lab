"""Inspect both answer paths on development questions, never the benchmark."""

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from pydantic import Field

from northstar.data import NonEmpty, Record, records_sha256, validate_unique
from northstar.evaluation import evaluation_rules
from northstar.generation import Generator, adapter_id
from northstar.ingestion import load_documents
from northstar.retrieval import Retriever
from northstar.settings import Settings, load_settings


class DevelopmentQuestion(Record):
    """Policy-based expectations for inspection, not an automatic truth score."""

    expected_sources: list[NonEmpty]
    should_abstain: bool
    expected_answer: str = Field(min_length=1)


def load_questions(settings, documents):
    """Validate the development split without reading training or evaluation."""
    path = settings.data_dir / "development/questions.json"
    questions = [
        DevelopmentQuestion.model_validate(row) for row in json.loads(path.read_text())
    ]
    validate_unique(questions)
    sources = {document.document_id for document in documents}
    for row in questions:
        if row.should_abstain == bool(row.expected_sources):
            raise ValueError(f"{row.id}: inconsistent answerability label")
        if not set(row.expected_sources) <= sources:
            raise ValueError(f"{row.id}: unknown policy source")
    return questions


def review(settings, output):
    """Save both raw and checked replies from one fixed development setup."""
    if output.exists():
        raise FileExistsError("Choose a new output file; existing runs are preserved")
    documents = load_documents(settings.data_dir / "knowledge_base")
    questions = load_questions(settings, documents)
    generator = Generator(settings)
    generator.load_adapter()
    index = Retriever(documents, settings)
    rows = []
    try:
        for i, question in enumerate(questions):
            hits = index.search(question.question, settings.top_k)
            systems = {}
            modes = ("baseline", "hybrid") if i % 2 == 0 else ("hybrid", "baseline")
            for mode in modes:
                systems[mode] = asdict(
                    generator.answer(question.question, hits, hybrid=mode == "hybrid")
                )
            rows.append(
                {
                    **question.model_dump(),
                    "hits": [asdict(hit) for hit in hits],
                    "systems": systems,
                }
            )
        result = {
            "settings": settings.model_dump(mode="json"),
            **evaluation_rules(),
            "policy_hashes": index.source_hashes,
            "development_records_sha256": records_sha256(questions),
            "adapter_id": adapter_id(settings),
            "training_source_sha256": sha256(
                (settings.data_dir / "training/instruction_examples.jsonl").read_bytes()
            ).hexdigest(),
            "rows": rows,
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
        return result
    finally:
        index.close()


def main():
    """Compare explicit settings without changing the app's defaults."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    values = load_settings().model_dump()
    for field in ("top_k", "max_new_tokens"):
        if (value := getattr(args, field)) is not None:
            values[field] = value
    result = review(Settings(**values), args.output)
    for row in result["rows"]:
        print(row["id"], {m: a["status"] for m, a in row["systems"].items()})
    print(f"Inspect raw replies and expectations in {args.output}")


if __name__ == "__main__":
    main()
