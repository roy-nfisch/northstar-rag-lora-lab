FROM ghcr.io/astral-sh/uv:0.13.5 AS uv
FROM ubuntu:26.04

COPY --from=uv /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*
ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/app/.cache/huggingface \
    HF_HUB_DISABLE_TELEMETRY=1 \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=2 \
    PATH=/opt/venv/bin:$PATH \
    NORTHSTAR_SERVE_ONLY=true \
    NORTHSTAR_ARTIFACT_DIR=/app/artifacts/served
WORKDIR /app
RUN uv python install 3.13.17
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-cache --no-dev --no-install-project --python 3.13.17
COPY src/ src/
COPY data/ data/
RUN uv sync --locked --no-cache --no-dev --no-editable --python 3.13.17 \
    && python -c "import torch; assert torch.version.cuda is None; assert not torch.backends.mps.is_available()" \
    && useradd --uid 10001 --create-home app \
    && mkdir -p /home/app/.cache/huggingface /app/artifacts/served/adapter \
    && chown -R app:app /home/app/.cache
USER 10001:10001
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/health', timeout=3).close()"
CMD ["python", "-m", "uvicorn", "northstar.api:app", "--host", "0.0.0.0", "--port", "8765", "--workers", "1", "--no-access-log"]
