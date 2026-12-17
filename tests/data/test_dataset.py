"""Focused checks of the data contracts, retrieval and answer/training safeguards."""

import json

import pytest

from northstar.data import (
    load_data,
)
from northstar.generation import (
    validate_answer,
)
from northstar.settings import Settings

pytestmark = pytest.mark.integration


def test_supplied_data_counts():
    docs, training, cases = load_data(Settings())
    assert (len(docs), len(training), len(cases)) == (6, 16, 14)


@pytest.mark.parametrize("target", ["unknown-source", "overlap", "unknown-context"])
def test_data_relationships(tmp_path, target):
    import shutil

    shutil.copytree("data", tmp_path / "data")
    settings = Settings(data_dir=tmp_path / "data")
    path = settings.data_dir / "evaluation/cases.json"
    cases = json.loads(path.read_text())
    if target == "unknown-source":
        cases[0]["expected_sources"] = ["missing"]
    elif target == "overlap":
        cases[0]["question"] = load_data(Settings())[1][0].question
    else:
        training_path = settings.data_dir / "training/instruction_examples.jsonl"
        rows = training_path.read_text().splitlines()
        row = json.loads(rows[0])
        row["context"] += " [missing]"
        rows[0] = json.dumps(row)
        training_path.write_text("\n".join(rows))
    path.write_text(json.dumps(cases))
    with pytest.raises(ValueError):
        load_data(settings)


def test_all_training_answers_follow_contract():
    for row in load_data(Settings())[1]:
        assert (
            validate_answer(row.answer, set(row.reference_ids), 0).status != "rejected"
        ), row.id
