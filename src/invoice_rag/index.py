"""Vector (embedded Qdrant) and BM25 (SQLite FTS5) indexes over high-value records only.

``sync()`` makes both indexes match ``store.high_value_records()``: it embeds only records whose
content hash or embedding model/revision changed, and deletes records that are no longer
high-value. Point ids are uuid5 of the SROIE id, so re-running is idempotent.

Embedded-mode note: qdrant-client's local mode scores every stored vector with numpy (exact
search). The HNSW parameters set on the collection only take effect on a Qdrant server.
"""

import sqlite3
import time
import uuid
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from qdrant_client import QdrantClient, models

from invoice_rag import store
from invoice_rag.records import Record

COLLECTION = "receipts"
_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "invoice-rag/sroie")

FTS_SCHEMA = (
    "CREATE VIRTUAL TABLE IF NOT EXISTS records_fts "
    "USING fts5(id UNINDEXED, content_hash UNINDEXED, text)"
)


class DocumentEmbedder(Protocol):
    model_name: str
    revision: str
    max_seq_length: int
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


@dataclass
class SyncReport:
    high_value: int
    embedded: int
    vectors_deleted: int
    fts_upserted: int
    fts_deleted: int
    embed_seconds: float
    total_seconds: float


def point_id(record_id: str) -> str:
    return str(uuid.uuid5(_NAMESPACE, record_id))


def open_qdrant(path: Path) -> QdrantClient:
    """Embedded Qdrant: one process holds the folder lock until ``close()``."""
    path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(path))


def _payload(r: Record, e: DocumentEmbedder) -> dict[str, Any]:
    return {
        "record_id": r.id,
        "vendor": r.vendor,
        "date": r.date,
        "total": r.total,
        "currency": r.currency,
        "content_hash": r.content_hash(),
        "embed_model": e.model_name,
        "embed_revision": e.revision,
        "embed_max_seq_length": e.max_seq_length,
    }


def _ensure_collection(client: QdrantClient, dim: int) -> None:
    if not client.collection_exists(COLLECTION):
        client.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
            hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100),
        )
        return
    params = client.get_collection(COLLECTION).config.params.vectors
    size = params.size if isinstance(params, models.VectorParams) else None
    if size != dim:
        raise ValueError(f"collection has dim {size}, embedder has {dim}: delete the Qdrant folder")


def indexed_vectors(client: QdrantClient) -> dict[str, tuple[str, str, str, int]]:
    """record_id -> (content_hash, model, revision, max_seq_length) for every stored point."""
    out: dict[str, tuple[str, str, str, int]] = {}
    offset: Any = None
    while True:
        points, offset = client.scroll(COLLECTION, limit=256, offset=offset, with_payload=True)
        for p in points:
            pl = p.payload or {}
            out[pl["record_id"]] = (
                pl["content_hash"],
                pl["embed_model"],
                pl["embed_revision"],
                pl["embed_max_seq_length"],
            )
        if offset is None:
            return out


def sync(conn: sqlite3.Connection, qdrant_path: Path, embedder: DocumentEmbedder) -> SyncReport:
    t0 = time.perf_counter()
    wanted = {r.id: r for r in store.high_value_records(conn)}

    with closing(open_qdrant(qdrant_path)) as client:
        _ensure_collection(client, embedder.dim)
        current = indexed_vectors(client)
        stale = sorted(set(current) - set(wanted))
        version = (embedder.model_name, embedder.revision, embedder.max_seq_length)
        todo = [r for rid, r in wanted.items() if current.get(rid) != (r.content_hash(), *version)]
        if stale:
            client.delete(COLLECTION, models.PointIdsList(points=[point_id(i) for i in stale]))
        t_embed = time.perf_counter()
        vectors = embedder.embed_documents([r.serialise() for r in todo]) if todo else []
        embed_seconds = time.perf_counter() - t_embed
        if todo:
            client.upsert(
                COLLECTION,
                points=[
                    models.PointStruct(id=point_id(r.id), vector=v, payload=_payload(r, embedder))
                    for r, v in zip(todo, vectors, strict=True)
                ],
            )

    conn.execute(FTS_SCHEMA)
    fts_current = dict(conn.execute("SELECT id, content_hash FROM records_fts").fetchall())
    fts_stale = [i for i in fts_current if i not in wanted]
    fts_todo = [r for rid, r in wanted.items() if fts_current.get(rid) != r.content_hash()]
    conn.executemany(
        "DELETE FROM records_fts WHERE id = ?", [(i,) for i in fts_stale + [r.id for r in fts_todo]]
    )
    conn.executemany(
        "INSERT INTO records_fts (id, content_hash, text) VALUES (?, ?, ?)",
        [(r.id, r.content_hash(), r.serialise()) for r in fts_todo],
    )
    conn.commit()
    return SyncReport(
        high_value=len(wanted),
        embedded=len(todo),
        vectors_deleted=len(stale),
        fts_upserted=len(fts_todo),
        fts_deleted=len(fts_stale),
        embed_seconds=round(embed_seconds, 3),
        total_seconds=round(time.perf_counter() - t0, 3),
    )
