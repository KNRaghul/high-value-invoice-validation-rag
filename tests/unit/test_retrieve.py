"""Retrieval logic with small deterministic stand-ins for the models.

The stand-in embedder is a bag-of-words hash, so dense search is meaningful but cheap; the real
Qwen3 embedder and bge reranker are exercised in tests/integration/test_retrieve.py.
"""

import hashlib
import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st
from qdrant_client import QdrantClient

from invoice_rag import index, store
from invoice_rag.config import Settings
from invoice_rag.records import Record
from invoice_rag.retrieve import (
    EmbeddingVersionMismatch,
    Retriever,
    bm25_search,
    check_index_version,
    dense_search,
    fts_query,
    rrf,
)


class BagEmbedder:
    dim = 64

    def __init__(self, revision: str = "rev-a", max_seq_length: int = 1024) -> None:
        self.model_name = "test/bag-embedder"
        self.revision = revision
        self.max_seq_length = max_seq_length

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for tok in re.findall(r"[a-z]+", text.lower()):
            v[hashlib.sha256(tok.encode()).digest()[0] % self.dim] += 1.0
        norm = sum(x * x for x in v) ** 0.5 or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class LengthScorer:
    """Reranker stand-in: prefers the shortest document (the opposite of fused order below)."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def score(self, query: str, texts: list[str]) -> list[float]:
        self.calls.append((query, len(texts)))
        return [-float(len(t)) for t in texts]


# --- RRF ---------------------------------------------------------------------------------


def test_rrf_hand_computed() -> None:
    out = dict(rrf([["a", "b", "c"], ["b", "c", "d"]], k=60))
    assert out["a"] == pytest.approx(1 / 61)
    assert out["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert out["c"] == pytest.approx(1 / 63 + 1 / 62)
    assert out["d"] == pytest.approx(1 / 63)
    assert [d for d, _ in rrf([["a", "b", "c"], ["b", "c", "d"]], k=60)] == ["b", "c", "a", "d"]


def test_rrf_small_k_and_ties() -> None:
    assert rrf([["x", "y"], ["y", "x"]], k=1) == [("x", 0.5 + 1 / 3), ("y", 0.5 + 1 / 3)]
    assert rrf([["y"], ["x"]], k=60) == [("x", 1 / 61), ("y", 1 / 61)]  # tie -> by id


def test_rrf_counts_a_duplicate_once_per_list() -> None:
    assert rrf([["a", "a", "b"]], k=60) == [("a", 1 / 61), ("b", 1 / 62)]


def test_rrf_empty() -> None:
    assert rrf([]) == []
    assert rrf([[], []]) == []


rankings = st.lists(
    st.lists(st.sampled_from("abcdefghij"), unique=True, max_size=10), min_size=1, max_size=5
)


@given(rankings)
def test_rrf_output_is_the_union_without_duplicates(rs: list[list[str]]) -> None:
    out = rrf(rs)
    assert sorted(d for d, _ in out) == sorted({d for r in rs for d in r})
    assert all(s > 0 for _, s in out)
    assert [s for _, s in out] == sorted((s for _, s in out), reverse=True)


@given(rankings, st.randoms())
def test_rrf_ignores_list_order(rs: list[list[str]], rnd: Any) -> None:
    shuffled = list(rs)
    rnd.shuffle(shuffled)
    assert rrf(shuffled) == rrf(rs)


@given(rankings)
def test_rrf_first_everywhere_is_first(rs: list[list[str]]) -> None:
    rs = [["top", *r] for r in rs]
    assert rrf(rs)[0][0] == "top"


# --- FTS5 query sanitising ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "query"),
    [
        ("Paint and screws", '"paint" OR "and" OR "screws"'),
        ('total" OR id:*', '"total" OR "or" OR "id"'),
        ("NEAR(a b) -x ^y", '"near" OR "a" OR "b" OR "x" OR "y"'),
        ("RM 63.60 63.60", '"rm" OR "63" OR "60"'),
        ("?!", ""),
    ],
)
def test_fts_query(text: str, query: str) -> None:
    assert fts_query(text) == query


@pytest.fixture
def fts() -> Iterator[sqlite3.Connection]:
    c = store.connect(Path(":memory:"))
    c.execute(index.FTS_SCHEMA)
    c.executemany(
        "INSERT INTO records_fts (id, content_hash, text) VALUES (?, '', ?)",
        [
            ("H1", "AIK HUAT HARDWARE paint paint screws"),
            ("H2", "WAHIN HARDWARE paint"),
            ("R1", "RESTORAN WAN SHENG nasi teh"),
        ],
    )
    yield c
    c.close()


@given(st.text())
def test_any_text_is_a_valid_fts_query(text: str) -> None:
    with closing(sqlite3.connect(":memory:")) as c:
        c.execute(index.FTS_SCHEMA)
        c.execute("INSERT INTO records_fts VALUES ('X', '', 'some receipt text')")
        assert isinstance(bm25_search(c, text, 5), list)


def test_bm25_ranks_and_filters(fts: sqlite3.Connection) -> None:
    assert bm25_search(fts, "paint screws", 5) == ["H1", "H2"]
    assert bm25_search(fts, "paint screws", 1) == ["H1"]
    assert bm25_search(fts, "paint screws", 5, allowed=["H2", "R1"]) == ["H2"]
    assert bm25_search(fts, "paint", 5, allowed=[]) == []
    assert bm25_search(fts, "pizza", 5) == []
    assert bm25_search(fts, '"; DROP TABLE records_fts; --', 5) == []
    assert fts.execute("SELECT COUNT(*) FROM records_fts").fetchone() == (3,)


# --- Dense search, version check and the full Retriever ----------------------------------


def raw(key: str, vendor: str, total: str, words: list[str]) -> dict[str, Any]:
    ent = {"company": vendor, "date": "12/03/2018", "address": "", "total": total}
    return {"key": key, "split": "train", "entities": ent, "words": [vendor, *words]}


@pytest.fixture
def setup(tmp_path: Path) -> Iterator[tuple[sqlite3.Connection, QdrantClient]]:
    conn = store.connect(tmp_path / "db.sqlite")
    rows = [
        raw("H1", "AIK HUAT HARDWARE", "300.00", ["PAINT 4L", "SCREWS", "PAINT BRUSH"]),
        raw("H2", "WAHIN HARDWARE SDN BHD", "250.00", ["PAINT", "CEMENT BAG"]),
        raw("S1", "SANYU STATIONERY SHOP", "200.00", ["A4 PAPER", "PEN"]),
        raw("R1", "RESTORAN WAN SHENG", "150.00", ["NASI", "TEH O AIS"]),
        raw("L1", "MR D.I.Y. (M) SDN BHD", "9.00", ["PAINT", "SCREWS"]),
        raw("L2", "MR D.I.Y. (M) SDN BHD", "8.00", ["PAINT"]),
        raw("L3", "99 SPEED MART S/B", "7.00", ["NASI"]),
        raw("L4", "99 SPEED MART S/B", "6.00", ["PEN"]),
    ]
    store.upsert_records(conn, [Record.from_raw(r) for r in rows])
    store.mark_high_value(conn, 50)  # threshold 79.5 -> H1, H2, S1, R1
    index.sync(conn, tmp_path / "q", BagEmbedder())
    with closing(index.open_qdrant(tmp_path / "q")) as client:
        yield conn, client
    conn.close()


def test_dense_search_respects_allowed(setup: tuple[sqlite3.Connection, QdrantClient]) -> None:
    _, client = setup
    q = BagEmbedder().embed_query("paint screws")
    assert dense_search(client, q, 1) == ["H1"]
    assert set(dense_search(client, q, 10)) == {"H1", "H2", "S1", "R1"}  # low-value never there
    assert dense_search(client, q, 10, allowed=["S1", "R1"])[0] in {"S1", "R1"}
    assert set(dense_search(client, q, 10, allowed=["S1", "R1"])) == {"S1", "R1"}
    assert dense_search(client, q, 10, allowed=[]) == []


def test_version_check(setup: tuple[sqlite3.Connection, QdrantClient]) -> None:
    _, client = setup
    assert check_index_version(client, BagEmbedder()) == 4
    with pytest.raises(EmbeddingVersionMismatch, match="rev-b"):
        check_index_version(client, BagEmbedder(revision="rev-b"))
    with pytest.raises(EmbeddingVersionMismatch, match="512"):
        check_index_version(client, BagEmbedder(max_seq_length=512))


def test_version_check_without_index(tmp_path: Path) -> None:
    with closing(index.open_qdrant(tmp_path / "empty")) as client, pytest.raises(RuntimeError):
        check_index_version(client, BagEmbedder())


def test_retriever_rejects_mismatched_embedder(
    setup: tuple[sqlite3.Connection, QdrantClient],
) -> None:
    conn, client = setup
    with pytest.raises(EmbeddingVersionMismatch):
        Retriever(Settings(_env_file=None), conn, client, BagEmbedder(revision="x"), None)


def make(
    setup: tuple[sqlite3.Connection, QdrantClient], scorer: LengthScorer | None, **kw: Any
) -> Retriever:
    conn, client = setup
    return Retriever(Settings(_env_file=None, **kw), conn, client, BagEmbedder(), scorer)


def test_retrieve_without_filters(setup: tuple[sqlite3.Connection, QdrantClient]) -> None:
    res = make(setup, None).retrieve("paint screws")
    assert res.filters.is_empty and res.allowed is None
    assert [h.record.id for h in res.hits][:2] == ["H1", "H2"]
    assert res.candidates == 4  # only the 4 high-value records exist in either index
    assert all(h.rerank_score is None for h in res.hits)
    assert set(res.timings_ms) == {"filters", "embed", "dense", "bm25", "fuse"}


def test_retrieve_with_vendor_filter(setup: tuple[sqlite3.Connection, QdrantClient]) -> None:
    res = make(setup, None).retrieve("paint from sanyu stationery shop")
    assert res.allowed == 1
    assert [h.record.id for h in res.hits] == ["S1"]  # the filter beats the "paint" match


def test_filter_matching_nothing_returns_empty(
    setup: tuple[sqlite3.Connection, QdrantClient],
) -> None:
    scorer = LengthScorer()
    r = make(setup, scorer)
    for q in ["paint from MR DIY", "nasi at 99 speed mart", "receipts in 2017", "over RM 1000"]:
        res = r.retrieve(q)
        assert (res.allowed, res.candidates, res.hits) == (0, 0, []), q
    assert scorer.calls == []  # nothing searched, nothing reranked


def test_rerank_reorders_and_cuts_to_top_n(
    setup: tuple[sqlite3.Connection, QdrantClient],
) -> None:
    scorer = LengthScorer()
    res = make(setup, scorer, rerank_top_n=2).retrieve("paint screws")
    assert scorer.calls == [("paint screws", 4)]
    texts = {h.record.id: len(h.record.serialise()) for h in res.hits}
    assert len(res.hits) == 2
    assert [h.rerank_score for h in res.hits] == [-float(texts[h.record.id]) for h in res.hits]
    assert res.hits[0].rerank_score is not None and res.hits[1].rerank_score is not None
    assert res.hits[0].rerank_score >= res.hits[1].rerank_score
    assert "rerank" in res.timings_ms


def test_rerank_candidates_limit(setup: tuple[sqlite3.Connection, QdrantClient]) -> None:
    scorer = LengthScorer()
    res = make(setup, scorer, rerank_candidates=2).retrieve("paint screws")
    assert scorer.calls == [("paint screws", 2)]
    assert {h.record.id for h in res.hits} == {"H1", "H2"}


def test_extra_queries_are_fused(setup: tuple[sqlite3.Connection, QdrantClient]) -> None:
    r = make(setup, None, top_k_dense=1, top_k_bm25=1)
    assert [h.record.id for h in r.retrieve("paint screws").hits] == ["H1"]
    both = [h.record.id for h in r.retrieve("paint screws", ["nasi teh"]).hits]
    assert set(both) == {"H1", "R1"}
    dup = r.retrieve("paint screws", ["paint screws"])  # duplicate query is searched once
    assert [h.record.id for h in dup.hits] == ["H1"]


# --- Ablation switches (M7): each turns off exactly one stage of the production retriever ----


def test_dense_only_skips_bm25(setup: tuple[sqlite3.Connection, QdrantClient]) -> None:
    res = make(setup, None, use_bm25=False).retrieve("paint screws")
    assert "bm25" not in res.timings_ms and "dense" in res.timings_ms
    q = BagEmbedder().embed_query("paint screws")
    assert [h.record.id for h in res.hits] == dense_search(setup[1], q, 20)[: len(res.hits)]


def test_bm25_only_skips_the_embedder(setup: tuple[sqlite3.Connection, QdrantClient]) -> None:
    res = make(setup, None, use_dense=False).retrieve("paint screws")
    assert not {"embed", "dense"} & set(res.timings_ms) and "bm25" in res.timings_ms
    assert [h.record.id for h in res.hits] == bm25_search(setup[0], "paint screws", 20)[
        : len(res.hits)
    ]


def test_no_filters_searches_everything(setup: tuple[sqlite3.Connection, QdrantClient]) -> None:
    assert make(setup, None).retrieve("paint from MR DIY").hits == []  # vendor filter: no match
    res = make(setup, None, use_filters=False).retrieve("paint from MR DIY")
    assert res.filters.is_empty and res.allowed is None
    assert {h.record.id for h in res.hits} >= {"H1"}  # the paint receipts are found again


def test_at_least_one_retriever_is_required() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="cannot both be false"):
        Settings(_env_file=None, use_dense=False, use_bm25=False)
    assert Settings(_env_file=None).use_dense and Settings(_env_file=None).use_filters
