"""HTTP API: a thin layer over ``pipeline``.

Run with one process (embedded Qdrant holds a folder lock):

    uvicorn --factory invoice_rag.api:create_app --host 127.0.0.1 --port 8000 --workers 1

All SQLite/Qdrant/model work runs on one worker thread (``ThreadPoolExecutor(max_workers=1)``),
created and torn down by the lifespan; concurrent /query and /ingest requests queue for it.
/health and /metrics never wait for the worker: they read counts cached at startup and after each
ingest (plus a short LLM-server check for /health).
"""

import asyncio
import contextvars
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal, Self, TypeVar

from fastapi import Body, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from invoice_rag import pipeline
from invoice_rag.config import Settings
from invoice_rag.logs import request_id, setup_logging
from invoice_rag.metrics import make_metrics, observe_query, set_counts

log = logging.getLogger(__name__)
T = TypeVar("T")

MAX_QUESTION_CHARS = 1000
# Ingest limits, ~3-4x the largest real SROIE row (153 words, longest 69 chars, 1,228 OCR chars,
# 1,989 bytes), so 3 receipts always fit the LLM context (RAG_LLM_NUM_CTX=8192).
MAX_INGEST_ROWS = 1000
MAX_WORDS = 500
MAX_WORD_CHARS = 200
MAX_OCR_CHARS = 5000
MAX_BODY_BYTES = 8 * 1024 * 1024
_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")
_SPLIT = r"^[A-Za-z0-9_-]{1,64}$"
# Keys start with a letter (SROIE: X51005663297). An all-digit key would let the grounding check,
# which blanks cited ids out of the answer before checking numbers, swallow an invented amount.
_KEY = r"^[A-Za-z][A-Za-z0-9_-]{0,63}$"
_METHODS = {"GET", "HEAD", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"}


# --- Request / response schemas ---------------------------------------------------------


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION_CHARS)
    ]
    multi_query: bool | None = None  # None = use RAG_MULTI_QUERY


class Source(BaseModel):
    record_id: str
    vendor: str
    date: str | None
    total: float | None
    currency: str


class QueryResponse(BaseModel):
    request_id: str
    status: Literal["answered", "not_found", "could_not_verify", "llm_error"]
    answer: str
    citations: list[str]
    found: bool
    sources: list[Source]
    attempts: int
    timings_ms: dict[str, float]


class Entities(BaseModel):
    model_config = ConfigDict(extra="forbid")
    company: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]
    date: Annotated[str, StringConstraints(max_length=64)] = ""
    address: Annotated[str, StringConstraints(max_length=500)] = ""
    total: Annotated[str, StringConstraints(max_length=64)] = ""


class IngestRow(BaseModel):
    """One SROIE-format row, the same shape as a line of data/raw/sroie.jsonl."""

    model_config = ConfigDict(extra="forbid")
    key: Annotated[str, StringConstraints(pattern=_KEY)]
    split: Annotated[str, StringConstraints(pattern=_SPLIT)] = "ingest"
    entities: Entities
    words: Annotated[
        list[Annotated[str, StringConstraints(max_length=MAX_WORD_CHARS)]],
        Field(max_length=MAX_WORDS),
    ]

    @model_validator(mode="after")
    def _ocr_fits_the_prompt(self) -> Self:
        if sum(len(w) for w in self.words) > MAX_OCR_CHARS:
            raise ValueError(f"words hold more than {MAX_OCR_CHARS} characters in total")
        return self


class IngestResponse(BaseModel):
    request_id: str
    received: int
    upserted: int
    threshold: float
    high_value: int
    embedded: int
    vectors_deleted: int
    fts_upserted: int
    fts_deleted: int
    embed_seconds: float
    total_seconds: float


# --- App ---------------------------------------------------------------------------------


def create_app(
    settings: Settings | None = None,
    build: Callable[[Settings], pipeline.Components] = pipeline.build_components,
) -> FastAPI:
    s = settings or Settings()
    setup_logging(s.log_level)
    metrics = make_metrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rag-worker")
        loop = asyncio.get_running_loop()
        try:
            comps = await loop.run_in_executor(executor, build, s)
        except BaseException:
            executor.shutdown(wait=True)
            raise
        app.state.executor, app.state.components = executor, comps
        try:
            app.state.counts = await loop.run_in_executor(executor, pipeline.counts, comps)
            log.info("startup complete", extra={"counts": app.state.counts})
            yield
        finally:
            await loop.run_in_executor(executor, pipeline.close_components, comps)
            executor.shutdown(wait=True)
            log.info("shutdown complete: Qdrant and SQLite closed")

    app = FastAPI(
        title="invoice-rag", version="0.1.0", lifespan=lifespan, max_body_size=MAX_BODY_BYTES
    )

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        """422 without echoing the input: FastAPI's default handler re-encodes it, which fails
        (500) on lone surrogates and deeply nested JSON, and would copy whole rows into logs."""
        errors = [{k: e.get(k) for k in ("type", "loc", "msg")} for e in exc.errors()]
        return JSONResponse({"detail": errors, "request_id": request_id.get()}, status_code=422)

    async def on_worker(fn: Callable[..., T], *args: Any) -> T:
        """Run ``fn`` on the single worker thread, inside a copy of this request's context."""
        ctx = contextvars.copy_context()
        metrics.worker_jobs.inc()
        try:
            return await asyncio.get_running_loop().run_in_executor(
                app.state.executor, ctx.run, fn, *args
            )
        finally:
            metrics.worker_jobs.dec()

    @app.middleware("http")
    async def request_context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        incoming = request.headers.get("x-request-id", "")
        rid = incoming if _REQUEST_ID.fullmatch(incoming) else uuid.uuid4().hex
        token = request_id.set(rid)
        t0 = time.perf_counter()
        try:
            try:
                response = await call_next(request)
            except Exception:
                log.exception("unhandled error")
                response = JSONResponse(
                    {"detail": "internal error", "request_id": rid}, status_code=500
                )
            seconds = time.perf_counter() - t0
            route = getattr(request.scope.get("route"), "path", "unmatched")
            method = request.method if request.method in _METHODS else "other"
            metrics.requests.labels(method, route, str(response.status_code)).inc()
            metrics.request_seconds.labels(route).observe(seconds)
            response.headers["X-Request-ID"] = rid
            log.info(
                "request",
                extra={
                    "method": request.method,
                    "route": route,
                    "status_code": response.status_code,
                    "duration_ms": round(seconds * 1000, 2),
                },
            )
            return response
        finally:
            request_id.reset(token)

    def then_count(fn: Callable[..., T]) -> Callable[..., T]:
        """Worker job: run ``fn``, then refresh the cached counts even if ``fn`` failed, so /health
        reports what is really stored (e.g. a half-synced index after a failed ingest)."""

        def job(c: pipeline.Components, *args: Any) -> T:
            try:
                return fn(c, *args)
            finally:
                c.conn.rollback()  # a failed write (e.g. "database is locked") must not keep locks
                app.state.counts = pipeline.counts(c)

        return job

    @app.post("/query", response_model=QueryResponse)
    async def query(body: QueryRequest) -> dict[str, Any]:
        try:
            out = await on_worker(
                then_count(pipeline.ask), app.state.components, body.question, body.multi_query
            )
        except pipeline.IndexNotReady as e:
            raise HTTPException(status_code=503, detail=str(e)) from e
        observe_query(metrics, out)
        return {**out, "request_id": request_id.get()}

    @app.post("/ingest", response_model=IngestResponse)
    async def ingest(
        rows: Annotated[list[IngestRow], Body(min_length=1, max_length=MAX_INGEST_ROWS)],
    ) -> dict[str, Any]:
        try:
            report = await on_worker(
                then_count(pipeline.ingest), app.state.components, [r.model_dump() for r in rows]
            )
        except pipeline.NoTotals as e:
            raise HTTPException(status_code=422, detail=str(e)) from e
        metrics.ingested_rows.inc(len(rows))
        return {**report, "request_id": request_id.get()}

    @app.get("/health")
    async def health() -> JSONResponse:
        llm = await asyncio.to_thread(pipeline.llm_status, app.state.components)
        body = pipeline.health(app.state.counts, llm, s.answer_model)
        return JSONResponse(body, status_code=200 if body["status"] == "ok" else 503)

    @app.get("/metrics")
    async def prometheus() -> Response:
        set_counts(metrics, app.state.counts)
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    return app
