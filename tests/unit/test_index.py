"""Index-sync logic with a small deterministic embedder.

These tests exercise index.sync()'s diffing, deletes and locking, not embedding quality, so they
use a hash-based stand-in for the model. The real Qwen3 model is covered by
tests/integration/test_embed_index.py.
"""

import hashlib
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from invoice_rag import index, store
from invoice_rag.records import Record


class HashEmbedder:
    dim = 8

    def __init__(self, revision: str = "rev-a", max_seq_length: int = 512) -> None:
        self.model_name = "test/hash-embedder"
        self.revision = revision
        self.max_seq_length = max_seq_length
        self.calls: list[int] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(len(texts))
        out = []
        for t in texts:
            raw = [b + 1.0 for b in hashlib.sha256(t.encode()).digest()[: self.dim]]
            norm = sum(x * x for x in raw) ** 0.5
            out.append([x / norm for x in raw])
        return out


def raw(key: str, total: float, vendor: str = "ACME TRADING") -> dict[str, Any]:
    return {
        "key": key,
        "split": "train",
        "entities": {"company": vendor, "date": "25/12/2018", "address": "", "total": f"{total}"},
        "words": [vendor, f"TOTAL {total}"],
    }


@pytest.fixture
def conn() -> Iterator[sqlite3.Connection]:
    c = store.connect(Path(":memory:"))
    store.upsert_records(c, [Record.from_raw(raw(f"X{i:02}", float(i))) for i in range(1, 13)])
    store.mark_high_value(c, 75)  # totals 1..12 -> threshold 9.25 -> X10, X11, X12
    yield c
    c.close()


def vector_ids(path: Path) -> set[str]:
    with closing(index.open_qdrant(path)) as client:
        return set(index.indexed_vectors(client))


def fts_ids(conn: sqlite3.Connection) -> set[str]:
    return {i for (i,) in conn.execute("SELECT id FROM records_fts")}


def test_point_id_is_deterministic_uuid() -> None:
    a = index.point_id("X51005230617")
    assert a == index.point_id("X51005230617")
    assert uuid.UUID(a).version == 5
    assert a != index.point_id("X51005230616")


def test_sync_indexes_only_high_value(conn: sqlite3.Connection, tmp_path: Path) -> None:
    rep = index.sync(conn, tmp_path / "q", HashEmbedder())
    high = {"X10", "X11", "X12"}
    assert (rep.high_value, rep.embedded, rep.fts_upserted) == (3, 3, 3)
    assert vector_ids(tmp_path / "q") == high
    assert fts_ids(conn) == high


def test_second_sync_embeds_nothing(conn: sqlite3.Connection, tmp_path: Path) -> None:
    e = HashEmbedder()
    index.sync(conn, tmp_path / "q", e)
    rep = index.sync(conn, tmp_path / "q", e)
    assert (rep.embedded, rep.vectors_deleted, rep.fts_upserted, rep.fts_deleted) == (0, 0, 0, 0)
    assert e.calls == [3]


def test_changed_record_reembeds_exactly_one(conn: sqlite3.Connection, tmp_path: Path) -> None:
    e = HashEmbedder()
    index.sync(conn, tmp_path / "q", e)
    store.upsert_records(conn, [Record.from_raw(raw("X11", 11.0, vendor="RENAMED SDN BHD"))])
    store.mark_high_value(conn, 75)
    rep = index.sync(conn, tmp_path / "q", e)
    assert (rep.embedded, rep.fts_upserted, rep.vectors_deleted) == (1, 1, 0)
    assert e.calls == [3, 1]
    with closing(index.open_qdrant(tmp_path / "q")) as client:
        assert len(client.retrieve(index.COLLECTION, [index.point_id("X11")])) == 1
        assert client.count(index.COLLECTION).count == 3  # upsert replaced, no duplicate point
    (text,) = conn.execute("SELECT text FROM records_fts WHERE id = 'X11'").fetchone()
    assert text.startswith("Vendor: RENAMED SDN BHD")


def test_percentile_change_adds_and_removes(conn: sqlite3.Connection, tmp_path: Path) -> None:
    e = HashEmbedder()
    index.sync(conn, tmp_path / "q", e)
    store.mark_high_value(conn, 50)  # threshold 6.5 -> X07..X12
    rep = index.sync(conn, tmp_path / "q", e)
    assert (rep.embedded, rep.vectors_deleted) == (3, 0)
    assert vector_ids(tmp_path / "q") == fts_ids(conn) == {f"X{i:02}" for i in range(7, 13)}
    store.mark_high_value(conn, 90)  # threshold 10.9 -> X11, X12
    rep = index.sync(conn, tmp_path / "q", e)
    assert (rep.embedded, rep.vectors_deleted, rep.fts_deleted) == (0, 4, 4)
    assert vector_ids(tmp_path / "q") == fts_ids(conn) == {"X11", "X12"}


def test_low_value_record_is_never_indexed(conn: sqlite3.Connection, tmp_path: Path) -> None:
    index.sync(conn, tmp_path / "q", HashEmbedder())
    low = {i for (i,) in conn.execute("SELECT id FROM records WHERE is_high_value = 0")}
    assert len(low) == 9
    assert not low & vector_ids(tmp_path / "q")
    assert not low & fts_ids(conn)


def test_new_embedding_revision_reembeds_everything(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    index.sync(conn, tmp_path / "q", HashEmbedder("rev-a"))
    rep = index.sync(conn, tmp_path / "q", HashEmbedder("rev-b"))
    assert rep.embedded == 3
    with closing(index.open_qdrant(tmp_path / "q")) as client:
        assert {v[2] for v in index.indexed_vectors(client).values()} == {"rev-b"}


def test_new_token_cap_reembeds_everything(conn: sqlite3.Connection, tmp_path: Path) -> None:
    index.sync(conn, tmp_path / "q", HashEmbedder(max_seq_length=512))
    rep = index.sync(conn, tmp_path / "q", HashEmbedder(max_seq_length=1024))
    assert rep.embedded == 3
    with closing(index.open_qdrant(tmp_path / "q")) as client:
        assert {v[3] for v in index.indexed_vectors(client).values()} == {1024}


def test_payload_carries_model_and_version(conn: sqlite3.Connection, tmp_path: Path) -> None:
    index.sync(conn, tmp_path / "q", HashEmbedder())
    with closing(index.open_qdrant(tmp_path / "q")) as client:
        (p,) = client.retrieve(index.COLLECTION, [index.point_id("X12")], with_payload=True)
    assert p.payload == {
        "record_id": "X12",
        "vendor": "ACME TRADING",
        "date": "2018-12-25",
        "total": 12.0,
        "currency": "MYR",
        "content_hash": Record.from_raw(raw("X12", 12.0)).content_hash(),
        "embed_model": "test/hash-embedder",
        "embed_revision": "rev-a",
        "embed_max_seq_length": 512,
    }


def test_lock_is_released_after_sync(conn: sqlite3.Connection, tmp_path: Path) -> None:
    index.sync(conn, tmp_path / "q", HashEmbedder())
    client = index.open_qdrant(tmp_path / "q")  # would raise if sync left the folder locked
    client.close()


def test_open_qdrant_twice_is_refused(tmp_path: Path) -> None:
    with closing(index.open_qdrant(tmp_path / "q")), pytest.raises(RuntimeError, match="already"):
        index.open_qdrant(tmp_path / "q")


def test_dimension_mismatch_is_refused(conn: sqlite3.Connection, tmp_path: Path) -> None:
    index.sync(conn, tmp_path / "q", HashEmbedder())
    other = HashEmbedder()
    other.dim = 4
    with pytest.raises(ValueError, match="dim 8"):
        index.sync(conn, tmp_path / "q", other)
