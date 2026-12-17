"""Keep the local dashboard's availability and error states unambiguous."""

import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]


def test_dashboard_uses_the_full_lab_name():
    path = ROOT / "monitoring/grafana/dashboards/northstar.json"
    dashboard = json.loads(path.read_text())
    assert dashboard["title"] == "Northstar RAG + LoRA Lab — local serving"
    assert dashboard["tags"] == ["northstar-rag-lora-lab"]


@pytest.fixture
def panels():
    path = ROOT / "monitoring/grafana/dashboards/northstar.json"
    return {panel["title"]: panel for panel in json.loads(path.read_text())["panels"]}


def test_availability_uses_scrape_health_not_old_app_counters(panels):
    panel = panels["App availability"]
    assert panel["targets"][0]["expr"] == 'up{job="northstar"}'
    assert panel["targets"][0]["instant"] is True
    defaults = panel["fieldConfig"]["defaults"]
    assert defaults["noValue"] == "Unknown"
    states = defaults["mappings"][0]["options"]
    assert states["0"] == {"text": "Down", "color": "red"}
    assert states["1"] == {"text": "Up", "color": "green"}
    assert defaults["mappings"][1]["options"]["result"]["text"] == "Unknown"


@pytest.mark.parametrize(
    "title,color", [("Client errors (4xx)", "orange"), ("Server errors (5xx)", "red")]
)
def test_error_colors_distinguish_zero_from_nonzero(panels, title, color):
    defaults = panels[title]["fieldConfig"]["defaults"]
    assert defaults["color"]["mode"] == "thresholds"
    assert defaults["thresholds"] == {
        "mode": "absolute",
        "steps": [{"color": "green", "value": None}, {"color": color, "value": 1}],
    }
