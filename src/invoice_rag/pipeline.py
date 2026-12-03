"""Shared orchestration for the CLI and the API: load, index, ingest, search, ask, health.

Everything that touches SQLite, Qdrant or a model goes through these functions. The CLI calls
them directly; the API calls them on its single worker thread, so the SQLite connection and the
embedded Qdrant client are only ever used by the thread that opened them.

Model libraries (torch, sentence-transformers) are imported inside the functions that need them,
so ``invoice-rag load`` stays fast.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Protocol

from invoice_rag import index, store
from invoice_rag.config import Settings
from invoice_rag.index import DocumentEmbedder
from invoice_rag.llm import LLMError, ServesModels, make_client
from invoice_rag.records import Record

if TYPE_CHECKING:
    from qdrant_client import QdrantClient

    from invoice_rag.retrieve import Retriever, Scorer


log = logging.getLogger(__name__)


class IndexNotReady(RuntimeError):
    """There is no vector index yet: run `invoice-rag index` or POST /ingest."""


class NoTotals(ValueError):
    """An ingest would leave no parseable total at all, so no threshold can be computed."""


class EmbedsBoth(DocumentEmbedder, Protocol):
    """One embedder serves documents (index, ingest) and queries (retrieve.QueryEmbedder)."""

    def embed_query(self, text: str) -> list[float]: ...


@dataclass
class Components:
    """Open resources for search and answering. Use from one thread only."""

    settings: Settings
    conn: sqlite3.Connection
    embedder: EmbedsBoth
    reranker: Scorer | None
    llm: ServesModels
    client: QdrantClient | None = None
    retriever: Retriever | None = None


# --- Batch commands (CLI) ----------------------------------------------------------------


def load(s: Settings) -> dict[str, Any]:
    """Parse the raw JSONL into SQLite and flag high-value records."""
    records = store.load_jsonl(s.raw_jsonl, s.currency)
    with closing(store.connect(s.db_path)) as conn:
        n = store.upsert_records(conn, records)
        store.set_meta(conn, "dataset_revision", s.dataset_revision)
        threshold = store.mark_high_value(conn, s.high_value_percentile)
        ((high, null_total, null_date),) = conn.execute(
            "SELECT SUM(is_high_value), SUM(total IS NULL), SUM(date IS NULL) FROM records"
        ).fetchall()
    return {
        "records": n,
        "high_value": high,
        "percentile": s.high_value_percentile,
        "threshold": round(threshold, 4),
        "null_total": null_total,
        "null_date": null_date,
        "db": str(s.db_path),
    }


def _quiet_model_loading() -> None:
    """No tqdm bars (weight loading, hub downloads) on stderr: it carries JSON logs only."""
    from huggingface_hub.utils import disable_progress_bars  # type: ignore[attr-defined]
    from transformers.utils import logging as hf_logging

    disable_progress_bars()
    hf_logging.disable_progress_bar()  # type: ignore[no-untyped-call]


def index_all(s: Settings) -> dict[str, Any]:
    """Embed and index new or changed high-value records."""
    from invoice_rag.embed import Embedder  # heavy import (torch)

    _quiet_model_loading()
    embedder = Embedder.from_settings(s)
    with closing(store.connect(s.db_path)) as conn:
        report = index.sync(conn, s.qdrant_path, embedder)
    return {
        **asdict(report),
        "embed_model": embedder.model_name,
        "embed_revision": embedder.revision,
    }


# --- Long-lived components (API, and CLI search/ask) -------------------------------------


def _open_index(c: Components) -> None:
    from invoice_rag.retrieve import Retriever

    c.client = index.open_qdrant(c.settings.qdrant_path)
    c.retriever = None
    if c.client.collection_exists(index.COLLECTION):
        c.retriever = Retriever(c.settings, c.conn, c.client, c.embedder, c.reranker)


def _reopen_index(c: Components) -> None:
    """Best effort. If the open fails (e.g. another process took the Qdrant folder lock while
    ingest had released it), leave the index closed: counts() reports index_ready=False, /health
    says degraded, and the next query retries."""
    try:
        _open_index(c)
    except (RuntimeError, sqlite3.Error) as e:  # Qdrant lock taken, or SQLite locked/broken
        _close_index(c)
        log.error("could not open the vector index", extra={"error": str(e)})


def _close_index(c: Components) -> None:
    if c.client is not None:
        c.client.close()
    c.client, c.retriever = None, None


def open_components(
    s: Settings, embedder: EmbedsBoth, reranker: Scorer | None, llm: ServesModels
) -> Components:
    """Open SQLite and Qdrant. A missing index is allowed (``retriever`` is None); an index
    built by a different embedder raises EmbeddingVersionMismatch, with everything closed."""
    c = Components(s, store.connect(s.db_path), embedder, reranker, llm)
    try:
        _open_index(c)
    except BaseException:
        close_components(c)
        raise
    return c


def build_components(s: Settings) -> Components:
    """Load the real models (embedder; the reranker only if RAG_USE_RERANKER) and the configured
    LLM client."""
    from invoice_rag.embed import Embedder
    from invoice_rag.retrieve import Reranker

    _quiet_model_loading()
    reranker = Reranker.from_settings(s) if s.use_reranker else None
    return open_components(s, Embedder.from_settings(s), reranker, make_client(s))


def close_components(c: Components) -> None:
    _close_index(c)
    c.conn.close()
    c.llm.close()


@contextmanager
def session(s: Settings) -> Iterator[Components]:
    c = build_components(s)
    try:
        yield c
    finally:
        close_components(c)


def _retriever(c: Components) -> Retriever:
    if c.retriever is None and c.client is None:  # closed by a failed reopen: try again
        _reopen_index(c)
    if c.retriever is None:
        raise IndexNotReady("no vector index yet: run `invoice-rag index` or POST /ingest")
    return c.retriever


# --- Operations ----------------------------------------------------------------------------


def ingest(c: Components, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Upsert SROIE-format rows, recompute the threshold over all records, sync both indexes.

    Adding receipts can move the threshold, so receipts that were not in the request can enter or
    leave the high-value set; ``embedded`` and ``vectors_deleted`` count those changes too.
    """
    records = [Record.from_raw(r, c.settings.currency) for r in rows]
    if all(r.total is None for r in records):
        ids = [r.id for r in records]
        marks = ", ".join("?" * len(ids))
        sql = f"SELECT 1 FROM records WHERE total IS NOT NULL AND id NOT IN ({marks}) LIMIT 1"
        others = c.conn.execute(sql, ids).fetchone()
        if others is None:
            raise NoTotals("no parseable total in the request or the store: no threshold possible")
    upserted = store.upsert_records(c.conn, records)
    threshold = store.mark_high_value(c.conn, c.settings.high_value_percentile)
    _close_index(c)  # sync() opens the Qdrant folder itself; the lock allows one client
    try:
        report = index.sync(c.conn, c.settings.qdrant_path, c.embedder)
    finally:
        _reopen_index(c)  # fresh Retriever: new vectors and new vendor names
    log.info(
        "ingest complete",
        extra={"received": len(rows), "upserted": upserted, **asdict(report)},
    )
    return {
        "received": len(rows),
        "upserted": upserted,
        "threshold": round(threshold, 4),
        **asdict(report),
    }


def search(c: Components, question: str) -> dict[str, Any]:
    res = _retriever(c).retrieve(question)
    return {
        "filters": asdict(res.filters),
        "allowed": res.allowed,
        "candidates": res.candidates,
        "hits": [
            {
                "record_id": h.record.id,
                "vendor": h.record.vendor,
                "date": h.record.date,
                "total": h.record.total,
                "rrf": round(h.rrf_score, 5),
                "rerank": None if h.rerank_score is None else round(h.rerank_score, 4),
            }
            for h in res.hits
        ],
        "timings_ms": res.timings_ms,
    }


def ask(c: Components, question: str, multi_query: bool | None = None) -> dict[str, Any]:
    """Full pipeline. ``multi_query`` overrides the configured setting for this call only."""
    from invoice_rag.answer import answer_question

    s = c.settings
    if multi_query is not None:
        s = s.model_copy(update={"multi_query": multi_query})
    log.debug("question", extra={"question": question})
    r = answer_question(question, _retriever(c), c.llm, s)
    shown = {h.record.id: h.record for h in r.retrieval.hits}
    timings = {**r.retrieval.timings_ms, **r.timings_ms}
    log.info(
        "query complete",
        extra={"status": r.status, "citations": r.citations, "timings_ms": timings},
    )
    return {
        "status": r.status,
        "answer": r.answer,
        "citations": r.citations,
        "found": r.found,
        "sources": [
            {
                "record_id": rid,
                "vendor": shown[rid].vendor,
                "date": shown[rid].date,
                "total": shown[rid].total,
                "currency": shown[rid].currency,
            }
            for rid in r.citations
        ],
        "attempts": r.attempts,
        "problems": r.problems,
        "queries": r.queries,
        "retrieved": list(shown),
        "timings_ms": timings,
    }


def counts(c: Components) -> dict[str, Any]:
    """Record, high-value and indexed-vector counts (cached by the API for /health)."""
    ((records, high),) = c.conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(is_high_value), 0) FROM records"
    ).fetchall()
    row = c.conn.execute("SELECT value FROM meta WHERE key = 'high_value_threshold'").fetchone()
    indexed = 0
    if c.client is not None and c.retriever is not None:
        indexed = c.client.count(index.COLLECTION).count
    return {
        "records": records,
        "high_value": high,
        "indexed": indexed,
        "threshold": None if row is None else round(float(row[0]), 4),
        "index_ready": c.retriever is not None,
    }


def llm_status(c: Components) -> dict[str, Any]:
    """Is the LLM server reachable, and does it have the configured models? Short timeout;
    safe to call off the worker thread (it only uses the thread-safe HTTP client)."""
    s = c.settings
    wanted = [s.answer_model, s.rewrite_model]
    try:
        available = set(c.llm.models())
    except LLMError as e:
        return {
            "backend": s.llm_backend,
            "reachable": False,
            "models_missing": wanted,
            "error": str(e),
        }
    missing = [m for m in wanted if m not in available and f"{m}:latest" not in available]
    return {"backend": s.llm_backend, "reachable": True, "models_missing": missing, "error": None}


def health(cached: dict[str, Any], llm: dict[str, Any], answer_model: str) -> dict[str, Any]:
    """``ok`` needs: an index, every high-value record indexed, the LLM reachable and the answer
    model present. A missing rewrite model is reported but only disables multi-query."""
    ok = (
        cached["index_ready"]
        and cached["high_value"] > 0
        and cached["indexed"] == cached["high_value"]
        and llm["reachable"]
        and answer_model not in llm["models_missing"]
    )
    return {"status": "ok" if ok else "degraded", **cached, "llm": llm}
