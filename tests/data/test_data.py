"""Focused checks of the data contracts, retrieval and answer/training safeguards."""

import pytest
from pydantic import ValidationError

from northstar.data import (
    EvaluationCase,
    Record,
    validate_unique,
)
from northstar.settings import Settings, load_settings

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "overrides",
    [{"unknown": 1}, {"top_k": 0}, {"min_score": float("nan")}, {"epochs": True}],
)
def test_bad_configuration(overrides):
    with pytest.raises(ValidationError):
        Settings(**overrides)


def test_env_override(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("NORTHSTAR_TOP_K", raising=False)
    (tmp_path / ".env").write_text("NORTHSTAR_TOP_K=2")
    assert load_settings().top_k == 2
    monkeypatch.setenv("NORTHSTAR_TOP_K", "4")
    assert load_settings().top_k == 4


def test_bad_data_and_duplicate_ids():
    rows = [Record(id="a", question="Sample question")]
    with pytest.raises(ValueError):
        validate_unique([rows[0], rows[0]])
    with pytest.raises(ValidationError):
        EvaluationCase(
            id="x",
            question="x",
            expected_sources=[],
            required_terms=[],
            forbidden_terms=[],
            should_abstain=False,
        )


def test_blank_metric_terms_and_whitespace_overlap_are_rejected():
    with pytest.raises(ValidationError):
        EvaluationCase(
            id="x",
            question="x",
            expected_sources=["refunds"],
            required_terms=[" "],
            forbidden_terms=[],
            should_abstain=False,
        )
    rows = [Record(id="a", question="Sample question")]
    copy = rows[0].model_copy(
        update={
            "id": "different",
            "question": "  " + rows[0].question.replace(" ", "  "),
        }
    )
    with pytest.raises(ValueError, match="duplicate"):
        validate_unique([rows[0], copy])
