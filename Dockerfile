# invoice-rag API image (CPU only). Models are NOT baked in: the Hugging Face cache and data/
# are mounted from the host, and the LLM runs in the host's Ollama (see docker-compose.yml).
FROM python:3.13.7-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.7 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/hf \
    HF_HUB_OFFLINE=1

WORKDIR /app

# Dependencies first (cached layer), then the project itself.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY LICENSE README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev

RUN useradd --create-home --uid 1000 app && mkdir -p /app/data /hf && chown app:app /app/data /hf
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
    CMD ["/app/.venv/bin/python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=8)"]

# One process: embedded Qdrant holds a folder lock. On SIGTERM uvicorn waits up to 330 s for
# in-flight requests, then cancels them; the job already on the worker thread still completes,
# then the lifespan closes Qdrant and SQLite. docker-compose.yml's stop_grace_period covers this.
CMD ["/app/.venv/bin/uvicorn", "--factory", "invoice_rag.api:create_app", \
     "--host", "0.0.0.0", "--port", "8000", "--workers", "1", \
     "--timeout-graceful-shutdown", "330"]
