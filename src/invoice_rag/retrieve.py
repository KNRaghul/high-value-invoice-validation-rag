"""Hybrid retrieval: deterministic filters -> dense (Qdrant) + BM25 (FTS5) -> RRF -> rerank.

Every stage searches high-value records only. A filter that matches no indexed record returns
an empty result; the filter is never dropped. Reciprocal Rank Fusion is implemented here
(score = sum over lists of 1 / (k + rank), rank from 1), not taken from a library.
"""

import math
import re
import sqlite3
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import torch
from qdrant_client import QdrantClient, models
from sentence_transformers import CrossEncoder

from invoice_rag import index, store
from invoice_rag.config import Settings
from invoice_rag.filters import Filters, VendorIndex, allowed_ids, extract_filters
from invoice_rag.records import Record

RERANK_MAX_LENGTH = 512  # bge-reranker-base position limit (query + document tokens)


class EmbeddingVersionMismatch(RuntimeError):
    """The query embedder differs from the model/revision/cap the index was built with."""


class QueryEmbedder(Protocol):
    model_name: str
    revision: str
    max_seq_length: int

    def embed_query(self, text: str) -> list[float]: ...


class Scorer(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


class Reranker:
    def __init__(self, model_name: str, revision: str) -> None:
        self.model_name = model_name
        self.revision = revision
        self._model = CrossEncoder(
            model_name,
            revision=revision,
            device="cpu",
            max_length=RERANK_MAX_LENGTH,
            model_kwargs={"dtype": torch.float32},
        )

    @classmethod
    def from_settings(cls, s: Settings) -> "Reranker":
        return cls(s.rerank_model, s.rerank_revision)

    def score(self, query: str, texts: list[str]) -> list[float]:
        out = self._model.predict(
            [(query, t) for t in texts], convert_to_numpy=True, show_progress_bar=False
        )
        return [float(x) for x in out]


def check_index_version(client: QdrantClient, embedder: QueryEmbedder) -> int:
    """Raise unless every stored vector was made by this embedder; return the vector count."""
    if not client.collection_exists(index.COLLECTION):
        raise RuntimeError("no vector index: run `invoice-rag index` first")
    stored = {v[1:] for v in index.indexed_vectors(client).values()}
    expected = (embedder.model_name, embedder.revision, embedder.max_seq_length)
    if stored and stored != {expected}:
        raise EmbeddingVersionMismatch(
            f"index built with {sorted(stored)}, query embedder is {expected}: "
            "run `invoice-rag index`"
        )
    return client.count(index.COLLECTION).count


def fts_query(text: str) -> str:
    """User text -> FTS5 query of quoted terms joined by OR (no FTS5 syntax gets through)."""
    terms = dict.fromkeys(re.findall(r"\w+", text.lower()))
    return " OR ".join(f'"{t}"' for t in terms)


def bm25_search(
    conn: sqlite3.Connection, text: str, k: int, allowed: list[str] | None = None
) -> list[str]:
    q = fts_query(text)
    if not q or allowed == []:
        return []
    sql, params = "SELECT id FROM records_fts WHERE records_fts MATCH ?", [q]
    if allowed is not None:
        sql += f" AND id IN ({', '.join('?' * len(allowed))})"
        params += allowed
    sql += " ORDER BY bm25(records_fts), id LIMIT ?"
    return [i for (i,) in conn.execute(sql, [*params, k])]


def dense_search(
    client: QdrantClient, vector: list[float], k: int, allowed: list[str] | None = None
) -> list[str]:
    if allowed == []:
        return []
    flt = None
    if allowed is not None:
        ids: list[int | str] = [index.point_id(i) for i in allowed]
        flt = models.Filter(must=[models.HasIdCondition(has_id=ids)])
    res = client.query_points(
        index.COLLECTION, query=vector, limit=k, query_filter=flt, with_payload=["record_id"]
    )
    return [str((p.payload or {})["record_id"]) for p in res.points]


def rrf(rankings: Sequence[Sequence[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion. Ties are broken by id so the output never depends on list order."""
    parts: dict[str, list[float]] = {}
    for ranking in rankings:
        for rank, doc in enumerate(dict.fromkeys(ranking), start=1):
            parts.setdefault(doc, []).append(1.0 / (k + rank))
    scores = {doc: math.fsum(p) for doc, p in parts.items()}
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


@dataclass
class Hit:
    record: Record
    rrf_score: float
    rerank_score: float | None = None


@dataclass
class Retrieval:
    filters: Filters
    allowed: int | None  # number of records passing the filters; None = no filter
    candidates: int  # fused candidates handed to the reranker
    hits: list[Hit]
    timings_ms: dict[str, float] = field(default_factory=dict)


class Retriever:
    def __init__(
        self,
        settings: Settings,
        conn: sqlite3.Connection,
        client: QdrantClient,
        embedder: QueryEmbedder,
        reranker: Scorer | None,
    ) -> None:
        check_index_version(client, embedder)
        self.s, self.conn, self.client = settings, conn, client
        self.embedder, self.reranker = embedder, reranker
        self.vendors = VendorIndex(
            v for (v,) in conn.execute("SELECT DISTINCT vendor FROM records")
        )

    def retrieve(self, question: str, extra_queries: Sequence[str] = ()) -> Retrieval:
        t: dict[str, float] = {}
        clock = time.perf_counter()

        def lap(name: str) -> None:
            nonlocal clock
            now = time.perf_counter()
            t[name] = round(t.get(name, 0.0) + (now - clock) * 1000, 2)
            clock = now

        filters = extract_filters(question, self.vendors) if self.s.use_filters else Filters()
        allowed = allowed_ids(self.conn, filters)
        lap("filters")
        if allowed == []:
            return Retrieval(filters, 0, 0, [], t)

        rankings: list[list[str]] = []
        for q in dict.fromkeys([question, *extra_queries]):
            if self.s.use_dense:
                vec = self.embedder.embed_query(q)
                lap("embed")
                rankings.append(dense_search(self.client, vec, self.s.top_k_dense, allowed))
                lap("dense")
            if self.s.use_bm25:
                rankings.append(bm25_search(self.conn, q, self.s.top_k_bm25, allowed))
                lap("bm25")
        fused = rrf(rankings, self.s.rrf_k)[: self.s.rerank_candidates]
        records = store.get_records(self.conn, [i for i, _ in fused])
        hits = [Hit(r, score) for r, (_, score) in zip(records, fused, strict=True)]
        lap("fuse")

        if self.reranker is not None and hits:
            scores = self.reranker.score(question, [h.record.serialise() for h in hits])
            for h, sc in zip(hits, scores, strict=True):
                h.rerank_score = sc
            hits.sort(key=lambda h: (-(h.rerank_score or 0.0), h.record.id))
            lap("rerank")
        return Retrieval(
            filters,
            None if allowed is None else len(allowed),
            len(hits),
            hits[: self.s.rerank_top_n],
            t,
        )
