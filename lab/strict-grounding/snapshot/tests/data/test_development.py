"""Development questions stay separate from the training and benchmark splits."""

import importlib.util
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from northstar.data import Record, load_data, validate_unique
from northstar.settings import Settings

pytestmark = pytest.mark.unit


def test_development_records_are_distinct_and_balanced():
    rows = json.loads(Path("data/development/questions.json").read_text())
    validate_unique([Record(id=r["id"], question=r["question"]) for r in rows])
    assert all(type(row["answerable"]) is bool for row in rows)
    policies, training, benchmark = load_data(Settings())
    sources = {doc.document_id for doc in policies}
    for row in rows:
        assert row["answerable"] == bool(row["expected_sources"])
        assert set(row["expected_sources"]) <= sources
        assert row["label_reason"].strip()
    known = {r.question.casefold() for r in (*training, *benchmark)}
    assert not known.intersection(row["question"].casefold() for row in rows)
    assert sum(row["answerable"] for row in rows) == 8
    assert sum(not row["answerable"] for row in rows) == 8


def test_development_runner_does_not_read_training_or_benchmark(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    data_dir = tmp_path / "data"
    for name in ("knowledge_base", "development"):
        shutil.copytree(root / "data" / name, data_dir / name)
    settings = Settings(data_dir=data_dir, artifact_dir=tmp_path / "artifacts")
    spec = importlib.util.spec_from_file_location(
        "check_development", root / "tools/check_development.py"
    )
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    monkeypatch.setattr(runner, "load_settings", lambda: settings)
    generator = SimpleNamespace(
        load_adapter=lambda: None,
        answer=lambda *args, **kwargs: SimpleNamespace(
            status="abstained", raw="", reason="low score"
        ),
    )
    monkeypatch.setattr(runner, "Generator", lambda settings: generator)
    index = SimpleNamespace(
        source_hashes={},
        close=lambda: None,
        search=lambda question, top_k: [SimpleNamespace(score=0.1)],
    )
    monkeypatch.setattr(runner, "Retriever", lambda documents, settings: index)
    runner.main()
    report = json.loads(
        (settings.artifact_dir / "reports/development.json").read_text()
    )
    assert len(report["rows"]) == 16
    assert not (data_dir / "training").exists()
    assert not (data_dir / "evaluation").exists()
