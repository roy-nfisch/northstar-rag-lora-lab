"""Check both answer paths on development questions, never the benchmark."""

import json

from northstar.generation import Generator
from northstar.ingestion import load_documents
from northstar.retrieval import Retriever
from northstar.settings import load_settings


def main():
    """Save raw replies, decisions, and retrieval scores for inspection."""
    settings = load_settings()
    questions = json.loads(
        (settings.data_dir / "development/questions.json").read_text()
    )
    documents = load_documents(settings.data_dir / "knowledge_base")
    generator = Generator(settings)
    generator.load_adapter()
    index = Retriever(documents, settings)
    rows = []
    try:
        for question in questions:
            hits = index.search(question["question"], settings.top_k)
            row = {**question, "top_score": hits[0].score, "systems": {}}
            for mode in ("baseline", "hybrid"):
                answer = generator.answer(
                    question["question"], hits, hybrid=mode == "hybrid"
                )
                row["systems"][mode] = {
                    "status": answer.status,
                    "raw": answer.raw,
                    "reason": answer.reason,
                }
            rows.append(row)
            print(
                question["id"],
                {m: a["status"] for m, a in row["systems"].items()},
                flush=True,
            )
    finally:
        index.close()
    for threshold in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        accepted = [row for row in rows if row["top_score"] >= threshold]
        print(
            threshold,
            "supported reaching generation:",
            sum(row["answerable"] for row in accepted),
            "unsupported reaching generation:",
            sum(not row["answerable"] for row in accepted),
        )
    report_dir = settings.artifact_dir / "reports"
    report_dir.mkdir(exist_ok=True, parents=True)
    path = report_dir / "development.json"
    path.write_text(
        json.dumps(
            {
                "settings": settings.model_dump(mode="json"),
                "policy_hashes": index.source_hashes,
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )
    print(path)


if __name__ == "__main__":
    main()
