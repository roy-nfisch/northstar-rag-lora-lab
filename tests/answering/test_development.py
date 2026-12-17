"""Keep development experiments separate and preserve failed-run cleanup."""

import importlib.util
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from northstar.data import load_data, validate_unique
from northstar.settings import Settings

pytestmark = pytest.mark.unit


@pytest.fixture
def runner():
    path = Path(__file__).resolve().parents[2] / "tools/check_development.py"
    spec = importlib.util.spec_from_file_location("check_development", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_questions_are_separate_and_labels_have_sources(runner):
    settings = Settings()
    documents, training, benchmark = load_data(settings)
    questions = runner.load_questions(settings, documents)
    validate_unique(questions)
    known = {r.question.casefold() for r in (*training, *benchmark)}
    assert not known.intersection(q.question.casefold() for q in questions)
    assert not {r.id for r in (*training, *benchmark)}.intersection(
        q.id for q in questions
    )
    assert sum(q.should_abstain for q in questions) == 4
    assert len(questions) == 12


def test_loader_does_not_read_benchmark_or_training(runner, tmp_path):
    settings = Settings(data_dir=tmp_path)
    (tmp_path / "development").mkdir()
    (tmp_path / "development/questions.json").write_text(
        json.dumps(
            [
                {
                    "id": "new",
                    "question": "Unknown?",
                    "expected_sources": [],
                    "should_abstain": True,
                    "expected_answer": "No policy evidence",
                }
            ]
        )
    )
    assert len(runner.load_questions(settings, [])) == 1
    assert not (tmp_path / "evaluation").exists()
    assert not (tmp_path / "training").exists()


def test_refuse_to_overwrite_and_close_index_on_error(runner, tmp_path, monkeypatch):
    settings = Settings()
    output = tmp_path / "report.json"
    output.write_text("original")
    with pytest.raises(FileExistsError):
        runner.review(settings, output)
    assert output.read_text() == "original"
    model, index = Mock(), Mock()
    model.answer.side_effect = ValueError("generation failed")
    monkeypatch.setattr(runner, "Generator", lambda settings: model)
    monkeypatch.setattr(runner, "Retriever", lambda documents, settings: index)
    index.search.return_value = []
    with pytest.raises(ValueError, match="generation failed"):
        runner.review(settings, tmp_path / "new.json")
    index.close.assert_called_once()
