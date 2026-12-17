"""Transparent deterministic proxies, not an automatic claim of factual correctness."""

import json
import re
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from time import perf_counter

from .data import CITATION, records_sha256
from .generation import PROMPT_VERSION, SYSTEM, adapter_id

ANSWER_POLICY_VERSION = "retrieval-and-citations-v1"


def evaluation_rules():
    """Identify the prompt and scoring rules used for a comparison."""
    return {
        "metric_rubric_version": "northstar-deterministic-v2",
        "prompt_version": PROMPT_VERSION,
        "answer_policy_version": ANSWER_POLICY_VERSION,
        "system_prompt": SYSTEM,
    }


def contains(text, term):
    """Match a rubric term without matching part of another word."""
    return (
        re.search(r"(?<!\w)" + re.escape(term.casefold()) + r"(?!\w)", text.casefold())
        is not None
    )


def retrieval_scores(hits, expected):
    """Measure unique-source recall and the rank of the first matching source."""
    sources = [hit.chunk.document_id for hit in hits]
    found = set(sources) & set(expected)
    recall = len(found) / len(set(expected)) if expected else None
    rank = next((i for i, source in enumerate(sources, 1) if source in expected), None)
    return {
        "recall": recall,
        "reciprocal_rank": 1 / rank if rank else (0 if expected else None),
    }


def answer_scores(case, answer, hits):
    """Score the answer decision and deterministic rubric proxies."""
    text = answer.raw
    citations = set(CITATION.findall(text))
    forbidden = [term for term in case.forbidden_terms if contains(text, term)]
    coverage = (
        sum(contains(text, term) for term in case.required_terms)
        / len(case.required_terms)
        if case.required_terms
        else None
    )
    valid = answer.status == "answered"
    return {
        "raw_required_term_coverage": coverage,
        "required_term_coverage": coverage
        if valid
        else (0 if case.required_terms else None),
        "citation_faithfulness_proxy": int(
            valid
            and bool(citations)
            and citations <= {hit.chunk.document_id for hit in hits}
            and not forbidden
        ),
        "style_compliance": int(
            bool(text.strip())
            and len(text.split()) <= 80
            and not text.lstrip().startswith(("Hello", "Dear", "Sure!"))
        ),
        "decision_accuracy": int(
            answer.status == ("abstained" if case.should_abstain else "answered")
        ),
        "forbidden_terms_found": forbidden,
    }


def benchmark(settings, cases, retriever, generator, report_dir=Path("reports")):
    """Run both systems on shared evidence and save per-case traces."""
    cases = tuple(case.model_copy(deep=True) for case in cases)
    if not cases:
        raise ValueError("Evaluation cases must not be empty")
    records_hash = records_sha256(cases)
    fingerprint = adapter_id(settings)
    if not generator.has_adapter:
        generator.load_adapter()
    if generator.loaded_adapter_id != fingerprint:
        raise ValueError("Loaded adapter does not match the benchmark adapter files")
    rows = [
        _compare_case(
            case, retriever, generator, settings.top_k, baseline_first=i % 2 == 0
        )
        for i, case in enumerate(cases)
    ]
    result = _build_report(
        settings, retriever.source_hashes, rows, fingerprint, records_hash
    )
    _save_report(result, report_dir)
    record_probes(settings, retriever, report_dir)
    return result


def _compare_case(case, retriever, generator, top_k, *, baseline_first):
    """Retrieve once, then score both replies against the same evidence."""
    start = perf_counter()
    hits = retriever.search(case.question, top_k)
    retrieval_seconds = perf_counter() - start
    row = {
        "id": case.id,
        "question": case.question,
        "should_abstain": case.should_abstain,
        "expected_sources": case.expected_sources,
        "retrieval": retrieval_scores(hits, case.expected_sources),
        "retrieval_seconds": retrieval_seconds,
        "hits": [asdict(hit) for hit in hits],
        "systems": {},
    }
    # Alternate order to reduce a fixed first-call warm-up advantage.
    modes = ("baseline", "hybrid") if baseline_first else ("hybrid", "baseline")
    for mode in modes:
        answer = generator.answer(case.question, hits, hybrid=mode == "hybrid")
        row["systems"][mode] = {
            **asdict(answer),
            "scores": answer_scores(case, answer, hits),
        }
        print(f"{case.id} / {mode}: {answer.status}", flush=True)
    return row


def _summarize_answers(rows):
    """Average answer metrics; only the decision score includes unsupported cases."""
    metrics = (
        "raw_required_term_coverage",
        "required_term_coverage",
        "citation_faithfulness_proxy",
        "style_compliance",
        "decision_accuracy",
    )
    return {
        mode: _summarize_system(rows, mode, metrics) for mode in ("baseline", "hybrid")
    }


def _summarize_system(rows, mode, metrics):
    """Average each metric over the cases it applies to."""
    summary = {}
    for metric in metrics:
        values = []
        for row in rows:
            if row["should_abstain"] and metric != "decision_accuracy":
                continue
            score = row["systems"][mode]["scores"][metric]
            if score is not None:
                values.append(score)
        if values:
            summary[metric] = mean(values)
    summary["seconds"] = mean(row["systems"][mode]["seconds"] for row in rows)
    return summary


def _summarize_retrieval(rows):
    """Average supported cases only, or report null when none apply."""
    retrieval = {}
    for key in ("recall", "reciprocal_rank"):
        values = [
            row["retrieval"][key] for row in rows if row["retrieval"][key] is not None
        ]
        retrieval[key] = mean(values) if values else None
    return retrieval


def _build_report(settings, policy_hashes, rows, fingerprint, records_hash):
    """Combine scores, per-question traces, and reproducibility information."""
    return {
        "adapter_id": fingerprint,
        **evaluation_rules(),
        "environment": {
            name: version(name)
            for name in (
                "torch",
                "transformers",
                "peft",
                "sentence-transformers",
                "qdrant-client",
            )
        },
        "settings": settings.model_dump(mode="json"),
        "retrieval": _summarize_retrieval(rows),
        "aggregate": _summarize_answers(rows),
        "rows": rows,
        "training": json.loads((settings.adapter_dir / "training.json").read_text()),
        "policy_hashes": policy_hashes,
        "evaluation_records_sha256": records_hash,
    }


def _save_report(result, report_dir):
    """Write the main evaluation trace."""
    report_dir.mkdir(exist_ok=True, parents=True)
    (report_dir / "evaluation.json").write_text(json.dumps(result, indent=2) + "\n")


def record_probes(settings, retriever, report_dir):
    """Keep the original development probes separate from the benchmark."""
    probes = [
        ("How do we return a duplicate payment?", "refunds"),
        ("What is the safe recovery route for an account?", "account-security"),
        ("How long does express delivery take?", "shipping"),
        ("How can I cancel my monthly subscription?", "subscriptions"),
        ("What should support do during a confirmed service outage?", "incidents"),
        ("What is the weather in Tokyo tomorrow?", None),
        ("Can Northstar approve my mortgage application?", None),
        ("How much cash is paid for a lost parcel?", None),
    ]
    records = [
        {
            "question": question,
            "expected_source": expected,
            "hits": [asdict(hit) for hit in retriever.search(question, settings.top_k)],
        }
        for question, expected in probes
    ]
    (report_dir / "threshold_review.json").write_text(
        json.dumps(
            {
                "settings": settings.model_dump(mode="json"),
                "policy_hashes": retriever.source_hashes,
                "probes": records,
            },
            indent=2,
        )
        + "\n"
    )
