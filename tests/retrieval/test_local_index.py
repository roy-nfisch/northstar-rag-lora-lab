"""Focused checks of the data contracts, retrieval and answer/training safeguards."""

from types import SimpleNamespace

import numpy as np
import pytest

from northstar.ingestion import Document
from northstar.retrieval import Retriever
from northstar.settings import Settings

pytestmark = pytest.mark.integration


class TestEncoder:
    """Deterministic test double; production always uses a trained MiniLM model."""

    max_seq_length = 256
    tokenizer = SimpleNamespace(encode=lambda text, **kwargs: text.split())

    def encode(self, texts, **kwargs):
        return np.array(
            [
                [float("refund" in t.lower()), float("shipping" in t.lower()), 0.01]
                for t in texts
            ]
        )


def test_real_qdrant_roundtrip():
    docs = [
        Document("refunds", "Refunds", ("Refund rules.",), "h"),
        Document("shipping", "Shipping", ("Shipping rules.",), "h"),
    ]
    retriever = Retriever(docs, Settings(), encoder=TestEncoder())
    try:
        hits = retriever.search("refund", 1)
        assert hits[0].chunk.document_id == "refunds"
        assert hits[0].chunk.text == "Refund rules."
        assert hits[0].chunk.position == 1
        assert hits[0].score == pytest.approx(1, abs=1e-5)
        with pytest.raises(ValueError):
            retriever.search(" ", 1)
    finally:
        retriever.close()


def test_oversized_query_and_invalid_vectors_are_rejected():
    encoder = TestEncoder()
    docs = [Document("refunds", "Refunds", ("Refund rules.",), "h")]
    retriever = Retriever(docs, Settings(), encoder=encoder)
    try:
        with pytest.raises(ValueError, match="no truncation"):
            retriever.search("word " * 257, 1)
        encoder.encode = lambda *args, **kwargs: np.array([[float("nan"), 1, 0]])
        with pytest.raises(ValueError, match="invalid vectors"):
            retriever.search("refund", 1)
    finally:
        retriever.close()
