"""Northstar RAG + LoRA Lab. Use one worker and publish only to loopback."""

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from time import monotonic

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .data import load_data, records_sha256
from .evaluation import benchmark, evaluation_rules
from .generation import Generator, adapter_id, adapter_training_source_matches
from .monitoring import Monitor
from .retrieval import Retriever
from .settings import load_settings
from .training import train

logger = logging.getLogger(__name__)


class Question(BaseModel):
    """Validate the question received by the prediction endpoint."""

    question: str = Field(min_length=1, max_length=2048, pattern=r"\S")


class Northstar:
    """One local index and one language model shared by both answer paths."""

    def __init__(self, settings):
        self.settings = settings
        documents, _, self.cases = load_data(settings)
        self.retriever = Retriever(documents, settings)
        self.generator = None
        self.loaded_id = None
        self.lock = Lock()
        self.monitor = Monitor()

    @property
    def trained(self):
        """Check that the required adapter files are present, without loading them."""
        return all(
            (self.settings.adapter_dir / name).is_file()
            for name in (
                "training.json",
                "adapter_config.json",
                "adapter_model.safetensors",
            )
        )

    def _adapter_id(self):
        """An unreadable adapter cannot be used or matched to saved scores."""
        try:
            return adapter_id(self.settings)
        except OSError:
            return None

    def _training_source_is_current(self):
        """Treat missing or unreadable adapter provenance as incompatible."""
        try:
            return adapter_training_source_matches(self.settings)
        except (OSError, ValueError, AttributeError):
            return False

    def model(self):
        """Discard partially loaded or replaced adapters before serving a baseline."""
        trained = self.trained
        current = self._adapter_id() if trained else None
        if trained and (current is None or not self._training_source_is_current()):
            self.generator = None
            self.loaded_id = None
            if current is None:
                raise HTTPException(
                    409, "Adapter files are unreadable. Check permissions."
                )
            raise HTTPException(
                409,
                "Adapter training source is missing or changed. Train a new adapter.",
            )
        if self.generator is None or self.loaded_id != current:
            self.generator = Generator(self.settings)
            self.loaded_id = None
            if current:
                try:
                    self.generator.load_adapter()
                except Exception as error:
                    # PEFT can modify the base model in place before raising.
                    self.generator = None
                    raise HTTPException(
                        409,
                        "Adapter could not load. Check its files or train in a new directory.",
                    ) from error
                self.loaded_id = current
        return self.generator

    def compare(self, question):
        """Compare both answer paths using the same retrieved passages."""
        hits = self.retriever.search(question, self.settings.top_k)
        warning = None
        try:
            model = self.model()
        except HTTPException as error:
            warning = error.detail
            model = Generator(self.settings)
        if not self.trained and self.settings.adapter_dir.exists():
            warning = "Incomplete adapter. Choose a new artifact directory and restart."
        answers = {"baseline": model.answer(question, hits)}
        if model.has_adapter:
            answers["hybrid"] = model.answer(question, hits, hybrid=True)
        for mode, answer in answers.items():
            if answer.status == "rejected":
                logger.warning(
                    "Reply rejected: mode=%s reason=%s max_new_tokens=%d",
                    mode,
                    answer.reason,
                    self.settings.max_new_tokens,
                )
        self.monitor.answers(answers)
        return {"answers": answers, "evidence": hits, "warning": warning}

    def _restart_reason(self):
        """Check whether the files still match the workspace loaded at startup."""
        documents, _, cases = load_data(self.settings)
        if self.retriever.source_hashes != {
            d.document_id: d.source_hash for d in documents
        }:
            return "Policies changed. Restart the lab."
        if records_sha256(cases) != records_sha256(self.cases):
            return "Evaluation cases changed. Restart the lab."
        return None

    def saved_results(self):
        """Read the last benchmark and flag results from a different setup."""
        path = self.settings.artifact_dir / "reports" / "evaluation.json"
        if not path.exists():
            return None
        run = json.loads(path.read_text())
        run["stale"] = (
            any(run.get(key) != value for key, value in evaluation_rules().items())
            or not self.trained
            or not self._training_source_is_current()
            or not run.get("adapter_id")
            or run["adapter_id"] != self._adapter_id()
            or run["settings"] != self.settings.model_dump(mode="json")
            or self._restart_reason() is not None
            or run.get("evaluation_records_sha256") != records_sha256(self.cases)
            or run["policy_hashes"] != self.retriever.source_hashes
        )
        return run

    def run(self, action):
        """Run one model operation at a time; return a conflict if busy."""
        # PEFT toggles the adapter on the shared model. Never interleave requests.
        if not self.lock.acquire(blocking=False):
            raise HTTPException(409, "The lab is busy. Try again shortly.")
        try:
            return action()
        except (ValueError, FileExistsError) as error:
            raise HTTPException(422, str(error)) from error
        finally:
            self.lock.release()

    def train_adapter(self):
        """Load the training split and save a new local adapter."""
        _, examples, _ = load_data(self.settings)
        return train(self.settings, examples)

    def evaluate(self):
        """Benchmark both paths against the current indexed policies."""
        if not self.trained:
            raise HTTPException(409, "Train the adapter first.")
        reason = self._restart_reason()
        if reason:
            raise HTTPException(409, reason)
        return benchmark(
            self.settings,
            self.cases,
            self.retriever,
            self.model(),
            report_dir=self.settings.artifact_dir / "reports",
        )


@asynccontextmanager
async def lifespan(app):
    """Open the workspace at app startup and close its index on shutdown."""
    workspace = Northstar(load_settings())
    app.state.workspace = workspace
    try:
        yield
    finally:
        workspace.retriever.close()


app = FastAPI(title="Northstar RAG + LoRA Lab", lifespan=lifespan)
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["localhost", "127.0.0.1", "testserver", "northstar"],
)


@app.middleware("http")
async def local_only(request: Request, call_next):
    """Reject cross-origin browser requests that change local state."""
    from fastapi.responses import JSONResponse

    origin = request.headers.get("origin")
    if (
        request.method == "POST"
        and origin
        and origin != str(request.base_url).rstrip("/")
    ):
        return JSONResponse({"detail": "Use the local lab page."}, status_code=403)
    return await call_next(request)


@app.middleware("http")
async def measure_requests(request: Request, call_next):
    """Record aggregate latency and error counts without retaining request data."""
    started = monotonic()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        request.app.state.workspace.monitor.request(status, monotonic() - started)


@app.get("/health")
def health(request: Request):
    """Confirm the app and policy index started, not model-answer correctness."""
    return {
        "status": "ok",
        "serve_only": request.app.state.workspace.settings.serve_only,
    }


@app.get("/api/metrics")
def metrics(request: Request):
    """Return process-local counters; polling requests count after the response."""
    return request.app.state.workspace.monitor.snapshot()


@app.get("/metrics", include_in_schema=False)
def prometheus_metrics(request: Request):
    """Expose the same aggregate counters to the optional Prometheus service."""
    return Response(
        request.app.state.workspace.monitor.prometheus(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@app.get("/api/workspace")
def workspace(request: Request):
    """Return the current adapter, cases, and retrieval settings."""
    service = request.app.state.workspace
    return {
        "trained": service.trained,
        "serve_only": service.settings.serve_only,
        "incomplete": service.settings.adapter_dir.exists() and not service.trained,
        "cases": service.cases,
        "chunks": service.retriever.chunks,
        "threshold": service.settings.min_score,
        "top_k": service.settings.top_k,
    }


@app.post("/api/ask")
def ask(payload: Question, request: Request):
    """Answer one question using the shared workspace."""
    service = request.app.state.workspace
    return service.run(lambda: service.compare(payload.question.strip()))


@app.post("/api/train")
def training(request: Request):
    """Train the local adapter without overwriting an existing one."""
    service = request.app.state.workspace
    if service.settings.serve_only:
        raise HTTPException(
            403, "Serving only. Train on the host, then restart with the saved adapter."
        )
    return service.run(service.train_adapter)


@app.post("/api/evaluate")
def evaluate(request: Request):
    """Benchmark both paths against the current indexed policies."""
    service = request.app.state.workspace
    if service.settings.serve_only:
        raise HTTPException(403, "Serving only. Run the comparison on the host.")
    return service.run(service.evaluate)


@app.get("/api/results")
def results(request: Request):
    """Return the saved comparison, if one exists."""
    service = request.app.state.workspace
    return service.run(service.saved_results)


app.mount("/", StaticFiles(directory=Path(__file__).with_name("web"), html=True))
