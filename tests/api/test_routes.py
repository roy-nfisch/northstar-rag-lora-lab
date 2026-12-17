import json
import shutil
from hashlib import sha256
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from northstar import api
from northstar.generation import Answer
from northstar.settings import Settings

pytestmark = pytest.mark.integration


@pytest.fixture
def client(monkeypatch, tmp_path):
    class Index:
        chunks = ()

        def __init__(self, documents, settings):
            self.calls = 0
            self.source_hashes = {d.document_id: d.source_hash for d in documents}

        def search(self, question, top_k):
            self.calls += 1
            return []

        def close(self):
            pass

    class Model:
        def __init__(self, settings):
            self.settings = settings
            self.has_adapter = False

        def load_adapter(self):
            self.loaded_adapter_id = api.adapter_id(self.settings)
            self.has_adapter = True

        def answer(self, question, hits, hybrid=False):
            return Answer("abstained", "No evidence", "", 0)

    monkeypatch.setattr(api, "Retriever", Index)
    monkeypatch.setattr(api, "Generator", Model)
    data_dir = tmp_path / "data"
    shutil.copytree(Path(__file__).resolve().parents[2] / "data", data_dir)
    settings = Settings(data_dir=data_dir, artifact_dir=tmp_path / "run")
    monkeypatch.setattr(api, "load_settings", lambda: settings)
    with TestClient(api.app) as client:
        yield client


def test_local_ui_and_shared_retrieval(client):
    page = client.get("/").text
    assert "<title>Northstar RAG + LoRA Lab</title>" in page
    assert "Northstar Support" not in page
    assert (
        client.get("/openapi.json").json()["info"]["title"]
        == "Northstar RAG + LoRA Lab"
    )
    assert client.get("/app.js").is_success
    assert not client.get("/api/workspace").json()["trained"]
    assert client.post("/api/evaluate").status_code == 409
    workspace = api.app.state.workspace
    write_adapter(workspace.settings)
    result = client.post("/api/ask", json={"question": "Where?"}).json()
    assert set(result["answers"]) == {"baseline", "hybrid"}
    assert workspace.retriever.calls == 1


def test_busy_and_foreign_requests(client):
    with api.app.state.workspace.lock:
        assert client.post("/api/train").status_code == 409
    assert (
        client.post(
            "/api/train", headers={"Origin": "https://other.invalid"}
        ).status_code
        == 403
    )
    assert client.post("/api/ask", json={"question": ""}).status_code == 422


def test_health_monitoring_and_serving_guards(client, monkeypatch):
    service = api.app.state.workspace
    service.settings.serve_only = True
    assert client.get("/health").json() == {"status": "ok", "serve_only": True}
    assert client.get("/api/workspace").json()["serve_only"] is True
    monkeypatch.setattr(service, "train_adapter", lambda: pytest.fail("must not train"))
    monkeypatch.setattr(service, "evaluate", lambda: pytest.fail("must not evaluate"))
    assert client.post("/api/train").status_code == 403
    assert client.post("/api/evaluate").status_code == 403
    before = client.get("/api/metrics").json()
    question = "PRIVATE-QUESTION"
    assert client.post("/api/ask", json={"question": question}).status_code == 200
    after = client.get("/api/metrics").json()
    assert after["requests"] == before["requests"] + 2
    assert after["client_errors"] == 2
    assert after["server_errors"] == 0
    assert after["answers"]["baseline"]["abstained"] == 1
    assert after["mean_response_seconds"] >= 0
    assert question not in json.dumps(after)


def test_monitoring_counts_failures_without_logging_content(
    client, monkeypatch, caplog
):
    service = api.app.state.workspace

    def fail(question):
        raise RuntimeError("PRIVATE-REPLY")

    monkeypatch.setattr(service, "compare", fail)
    # TestClient reraises application errors after the middleware records them.
    with pytest.raises(RuntimeError, match="PRIVATE-REPLY"):
        client.post("/api/ask", json={"question": "PRIVATE-QUESTION"})
    metrics = client.get("/api/metrics").json()
    assert metrics["server_errors"] == 1
    assert "PRIVATE" not in json.dumps(metrics)
    assert "PRIVATE" not in caplog.text


def test_monitoring_includes_blocked_origins_and_invalid_hosts(client):
    assert (
        client.post("/api/ask", headers={"Origin": "http://other.invalid"}).status_code
        == 403
    )
    assert client.get("/health", headers={"Host": "other.invalid"}).status_code == 400
    assert client.get("/api/metrics").json()["client_errors"] == 2


def test_prometheus_scrape_uses_the_same_private_counters(client):
    client.post("/api/ask", json={"question": "PRIVATE-QUESTION"})
    reply = client.get("/metrics", headers={"Host": "northstar:8765"})
    assert reply.status_code == 200
    assert reply.headers["content-type"] == "text/plain; version=0.0.4; charset=utf-8"
    assert 'northstar_answers_total{mode="baseline",status="abstained"} 1' in reply.text
    assert "PRIVATE" not in reply.text
    assert "# TYPE northstar_http_requests_total counter" in reply.text
    assert reply.text.endswith("\n")


def write_adapter(settings):
    folder = settings.adapter_dir
    folder.mkdir(parents=True, exist_ok=True)
    source = settings.data_dir / "training/instruction_examples.jsonl"
    (folder / "training.json").write_text(
        json.dumps({"training_source_sha256": sha256(source.read_bytes()).hexdigest()})
    )
    (folder / "adapter_config.json").write_text("{}")
    (folder / "adapter_model.safetensors").write_bytes(b"weights")


def test_whitespace_question_skips_retrieval(client):
    response = client.post("/api/ask", json={"question": "  \t\n "})
    assert response.status_code == 422
    assert api.app.state.workspace.retriever.calls == 0


@pytest.mark.parametrize("filename", ["adapter_model.safetensors", "training.json"])
def test_unreadable_adapter_after_load_keeps_baseline(client, monkeypatch, filename):
    service = api.app.state.workspace
    write_adapter(service.settings)
    assert client.post("/api/evaluate").is_success
    read_bytes = Path.read_bytes

    def deny_read(path):
        if path == service.settings.adapter_dir / filename:
            raise PermissionError("private path")
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", deny_read)
    reply = client.post("/api/ask", json={"question": "Where?"}).json()
    assert set(reply["answers"]) == {"baseline"}
    assert "unreadable" in reply["warning"]
    assert "private path" not in reply["warning"]
    assert service.loaded_id is None
    assert client.get("/api/results").json()["stale"]
    assert client.post("/api/evaluate").status_code == 409


def test_incomplete_and_broken_adapter_keep_baseline(client, monkeypatch):
    folder = api.app.state.workspace.settings.adapter_dir
    folder.mkdir(parents=True)
    (folder / "training.json").write_text("{}")
    assert client.get("/api/workspace").json()["incomplete"]
    assert client.post("/api/evaluate").status_code == 409
    payload = {"question": "Where?"}
    assert "Incomplete" in client.post("/api/ask", json=payload).json()["warning"]

    def broken(self):
        raise ValueError("invalid weights")

    write_adapter(api.app.state.workspace.settings)
    monkeypatch.setattr(api.Generator, "load_adapter", broken)
    result = client.post("/api/ask", json=payload).json()
    assert result["warning"]
    assert set(result["answers"]) == {"baseline"}
    assert client.post("/api/evaluate").status_code == 409


def test_replaced_weights_mark_saved_scores_stale(client, monkeypatch):
    service = api.app.state.workspace
    monkeypatch.setattr(
        api, "train", lambda settings, examples: write_adapter(settings)
    )
    assert client.post("/api/train").is_success
    assert client.post("/api/evaluate").is_success
    assert (service.settings.artifact_dir / "reports/evaluation.json").is_file()
    assert not client.get("/api/results").json()["stale"]
    previous = service.model()
    (service.settings.adapter_dir / "adapter_model.safetensors").write_bytes(b"new")
    assert client.get("/api/results").json()["stale"]
    assert service.model() is not previous


def test_changed_training_source_invalidates_cached_adapter_and_report(client):
    service = api.app.state.workspace
    write_adapter(service.settings)
    question = {"question": "Where?"}
    assert "hybrid" in client.post("/api/ask", json=question).json()["answers"]
    assert client.post("/api/evaluate").is_success
    assert not client.get("/api/results").json()["stale"]

    source = service.settings.data_dir / "training/instruction_examples.jsonl"
    source.write_text(source.read_text() + "\n")

    assert client.get("/api/results").json()["stale"]
    assert client.post("/api/evaluate").status_code == 409
    reply = client.post("/api/ask", json=question).json()
    assert set(reply["answers"]) == {"baseline"}
    assert "training source" in reply["warning"]
    assert service.loaded_id is None


def test_policy_edit_marks_scores_stale_before_and_after_restart(client):
    settings = api.app.state.workspace.settings
    write_adapter(settings)
    assert client.post("/api/evaluate").is_success
    assert not client.get("/api/results").json()["stale"]

    policy = settings.data_dir / "knowledge_base/refunds.md"
    policy.write_text(policy.read_text() + "\n\nUpdated policy text.\n")
    assert client.get("/api/results").json()["stale"]
    assert client.post("/api/evaluate").status_code == 409

    with TestClient(api.app) as restarted:
        assert restarted.get("/api/results").json()["stale"]
        assert restarted.post("/api/evaluate").is_success
        assert not restarted.get("/api/results").json()["stale"]


@pytest.mark.parametrize(
    "field", ["prompt_version", "system_prompt", "metric_rubric_version"]
)
def test_old_evaluation_rules_mark_scores_stale(client, field):
    settings = api.app.state.workspace.settings
    write_adapter(settings)
    assert client.post("/api/evaluate").is_success
    path = settings.artifact_dir / "reports/evaluation.json"
    report = json.loads(path.read_text())
    assert report[field]
    report[field] = "previous"
    path.write_text(json.dumps(report))
    assert client.get("/api/results").json()["stale"]


def test_changed_cases_require_restart_before_benchmark(client):
    service = api.app.state.workspace
    write_adapter(service.settings)
    assert client.post("/api/evaluate").is_success
    shown_cases = client.get("/api/workspace").json()["cases"]
    case_path = service.settings.data_dir / "evaluation/cases.json"
    cases = json.loads(case_path.read_text())
    cases[0]["question"] += " Please explain."
    case_path.write_text(json.dumps(cases))

    assert client.get("/api/workspace").json()["cases"] == shown_cases
    assert client.get("/api/results").json()["stale"]
    response = client.post("/api/evaluate")
    assert response.status_code == 409
    assert response.json()["detail"] == "Evaluation cases changed. Restart the lab."

    with TestClient(api.app) as restarted:
        assert (
            restarted.get("/api/workspace").json()["cases"][0]["question"]
            == cases[0]["question"]
        )
        rerun = restarted.post("/api/evaluate")
        assert rerun.is_success
        assert rerun.json()["rows"][0]["question"] == cases[0]["question"]


@pytest.mark.parametrize(
    "reason", ["generation reached token limit", "missing or unrecognised citation"]
)
def test_failed_reply_logs_only_category(client, monkeypatch, caplog, reason):
    private_question = "PRIVATE CUSTOMER QUESTION"
    private_reply = "PRIVATE GENERATED TEXT"

    def rejected(self, question, hits, hybrid=False):
        return Answer("rejected", "", private_reply, 0, reason)

    monkeypatch.setattr(api.Generator, "answer", rejected)
    with caplog.at_level("WARNING", logger="northstar.api"):
        response = client.post("/api/ask", json={"question": private_question})
    assert response.is_success
    assert response.json()["answers"]["baseline"]["reason"] == reason
    assert f"mode=baseline reason={reason}" in caplog.text
    assert "max_new_tokens=80" in caplog.text
    assert private_question not in caplog.text
    assert private_reply not in caplog.text
