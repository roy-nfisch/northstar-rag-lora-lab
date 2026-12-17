"""Check report output with a local model and index double."""

import json
from types import SimpleNamespace

import pytest

from northstar.data import load_data, records_sha256
from northstar.evaluation import adapter_id, benchmark
from northstar.generation import Answer
from northstar.settings import Settings

pytestmark = pytest.mark.integration


def test_unsupported_subset_uses_actual_records_and_skips_retrieval_metrics(tmp_path):
    settings = Settings(artifact_dir=tmp_path)
    _, _, original = load_data(settings)
    case = next(row for row in original if row.should_abstain)
    case = case.model_copy(update={"question": "Unanswerable revised question?"})

    settings.adapter_dir.mkdir()
    for name in ("adapter_model.safetensors", "adapter_config.json", "training.json"):
        (settings.adapter_dir / name).write_text("{}")
    seen = []

    def answer(question, hits, *, hybrid):
        seen.append((question, hybrid))
        return Answer("abstained" if hybrid else "rejected", "", "", 0)

    index = SimpleNamespace(source_hashes={}, search=lambda question, top_k: [])
    generator = SimpleNamespace(
        has_adapter=True, loaded_adapter_id=adapter_id(settings), answer=answer
    )
    report_dir = tmp_path / "report"
    result = benchmark(settings, iter([case]), index, generator, report_dir)
    saved = json.loads((report_dir / "evaluation.json").read_text())

    assert seen == [(case.question, False), (case.question, True)]
    assert saved == result
    assert saved["evaluation_records_sha256"] == records_sha256([case])
    assert saved["evaluation_records_sha256"] != records_sha256(original)
    assert saved["retrieval"] == {"recall": None, "reciprocal_rank": None}
    assert saved["rows"][0]["retrieval"] == saved["retrieval"]
    assert saved["aggregate"]["baseline"]["decision_accuracy"] == 0
    assert saved["aggregate"]["hybrid"]["decision_accuracy"] == 1
    assert "required_term_coverage" not in saved["aggregate"]["hybrid"]


def test_empty_benchmark_has_a_clear_error():
    with pytest.raises(ValueError, match="Evaluation cases must not be empty"):
        benchmark(Settings(), [], None, None)


def test_loaded_adapter_must_match_report_fingerprint(tmp_path):
    settings = Settings(artifact_dir=tmp_path)
    _, _, cases = load_data(settings)
    settings.adapter_dir.mkdir()
    for name in ("adapter_model.safetensors", "adapter_config.json", "training.json"):
        (settings.adapter_dir / name).write_text("{}")
    previously_loaded = adapter_id(settings)
    (settings.adapter_dir / "adapter_model.safetensors").write_bytes(b"new weights")
    generator = SimpleNamespace(has_adapter=True, loaded_adapter_id=previously_loaded)
    report_dir = tmp_path / "report"

    with pytest.raises(ValueError, match="Loaded adapter does not match"):
        benchmark(settings, cases[:1], None, generator, report_dir)
    assert not report_dir.exists()
