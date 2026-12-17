"""Focused checks of the data contracts, retrieval and answer/training safeguards."""

import pytest

from northstar.ingestion import Document, chunk_document, load_documents

pytestmark = pytest.mark.unit


def test_chunking_keeps_text_and_budget():
    doc = Document(
        "test", "Title", ("One two three. Four five six. Seven eight.",), "hash"
    )
    chunks = list(chunk_document(doc, lambda text: len(text.split()), limit=5))
    assert len(chunks) > 1
    assert " ".join(c.text for c in chunks) == doc.paragraphs[0]
    assert all(len(c.encoder_input.split()) <= 5 for c in chunks)
    assert [c.position for c in chunks] == list(range(1, len(chunks) + 1))


def test_invalid_markdown(tmp_path):
    (tmp_path / "broken.md").write_text("no heading")
    with pytest.raises(ValueError, match="title"):
        load_documents(tmp_path)
