"""Check fixed monitoring categories and copies without running a language model."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from northstar.monitoring import Monitor
from northstar.settings import Settings, load_settings

pytestmark = pytest.mark.unit


def test_parallel_counters_and_independent_snapshot():
    monitor = Monitor()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: monitor.request(200, 0.25), range(100)))
    monitor.request(422, 0.5)
    monitor.request(500, 0.5)
    monitor.answers(
        {
            "baseline": SimpleNamespace(status="answered"),
            "hybrid": SimpleNamespace(status="rejected"),
        }
    )
    snapshot = monitor.snapshot()
    assert snapshot["requests"] == 102
    assert snapshot["client_errors"] == snapshot["server_errors"] == 1
    assert snapshot["answers"]["baseline"]["answered"] == 1
    assert snapshot["answers"]["hybrid"]["rejected"] == 1
    snapshot["answers"]["hybrid"]["rejected"] = 999
    assert monitor.snapshot()["answers"]["hybrid"]["rejected"] == 1
    exported = monitor.prometheus()
    assert "northstar_http_requests_total 102\n" in exported
    assert 'northstar_answers_total{mode="hybrid",status="rejected"} 1\n' in exported
    assert exported.count("# TYPE northstar_answers_total counter") == 1
    assert (
        sum(
            line.startswith("northstar_answers_total{")
            for line in exported.splitlines()
        )
        == 6
    )


def test_serving_mode_environment(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NORTHSTAR_SERVE_ONLY", "true")
    assert load_settings().serve_only is True
    monkeypatch.setenv("NORTHSTAR_SERVE_ONLY", "false")
    assert load_settings().serve_only is False
    assert Settings(serve_only=True).model_dump() == Settings().model_dump()
