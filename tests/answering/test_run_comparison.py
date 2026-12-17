"""Check the thin script without loading language models."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytestmark = pytest.mark.unit


@pytest.fixture
def runner(monkeypatch, tmp_path):
    path = Path(__file__).resolve().parents[2] / "tools/run_comparison.py"
    spec = importlib.util.spec_from_file_location("run_comparison", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    settings = SimpleNamespace(artifact_dir=tmp_path, adapter_dir=tmp_path / "adapter")
    monkeypatch.setattr(module, "load_settings", lambda: settings)
    monkeypatch.setattr(
        module, "load_data", lambda s: ("documents", "examples", "cases")
    )
    for name in ("train", "Retriever", "Generator", "benchmark"):
        monkeypatch.setattr(module, name, Mock())
    module.benchmark.return_value = {"aggregate": {}}
    return module


@pytest.mark.parametrize("action", ["train", "evaluate", "train-and-evaluate"])
def test_script_selects_only_requested_operations(runner, monkeypatch, action):
    monkeypatch.setattr(sys, "argv", ["run_comparison.py", action])
    runner.main()
    assert runner.train.call_count == (action != "evaluate")
    assert runner.benchmark.call_count == (action != "train")
    assert runner.Generator.call_count == (action != "train")
    if action != "train":
        runner.Retriever.return_value.close.assert_called_once()


def test_index_closed_when_comparison_fails(runner, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_comparison.py", "evaluate"])
    runner.benchmark.side_effect = ValueError("adapter mismatch")
    with pytest.raises(ValueError, match="adapter mismatch"):
        runner.main()
    runner.Retriever.return_value.close.assert_called_once()
