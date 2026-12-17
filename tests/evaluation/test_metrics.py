"""Focused checks of the data contracts, retrieval and answer/training safeguards."""

from dataclasses import replace

import pytest

from northstar.data import (
    EvaluationCase,
)
from northstar.evaluation import answer_scores, contains, retrieval_scores
from northstar.generation import (
    Answer,
)
from northstar.ingestion import Document, chunk_document
from northstar.retrieval import Hit

pytestmark = pytest.mark.unit


def test_metrics_deduplicate_sources_and_handle_abstention():
    case = EvaluationCase(
        id="updates",
        question="How often?",
        expected_sources=["incidents"],
        required_terms=["30 minutes"],
        forbidden_terms=[],
        should_abstain=False,
    )
    unsupported = case.model_copy(
        update={"expected_sources": [], "should_abstain": True}
    )
    chunk = next(chunk_document(Document("refunds", "Title", ("Text",), "h"), len))
    hits = [Hit(chunk, 0.8), Hit(replace(chunk, position=2), 0.7)]
    assert retrieval_scores(hits, ["refunds", "shipping"]) == {
        "recall": 0.5,
        "reciprocal_rank": 1,
    }
    assert retrieval_scores(hits, []) == {"recall": None, "reciprocal_rank": None}
    answer = Answer("answered", "", "30 minutes [incidents]", 0)
    score = answer_scores(
        case, answer, [Hit(replace(chunk, document_id="incidents"), 0.8)]
    )
    assert score["required_term_coverage"] == 1
    assert score["citation_faithfulness_proxy"] == 1
    uncited = Answer("rejected", "", "30 minutes", 0, "missing citation")
    independent = answer_scores(case, uncited, [])
    assert independent["raw_required_term_coverage"] == 1
    assert independent["required_term_coverage"] == 0
    assert independent["style_compliance"] == 1
    assert contains("cannot", "not") is False
    assert (
        answer_scores(unsupported, Answer("rejected", "", "", 0), [])[
            "decision_accuracy"
        ]
        == 0
    )
