"""Real Qwen3 embedder + real bge-reranker-base at their pinned revisions, end to end.

Run with: pytest -m integration
"""

import sqlite3
from collections.abc import Iterator
from contextlib import closing
from typing import Any

import pytest
import torch

from invoice_rag import index, store
from invoice_rag.config import Settings
from invoice_rag.embed import Embedder
from invoice_rag.records import Record
from invoice_rag.retrieve import RERANK_MAX_LENGTH, Reranker, Retriever

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def embedder() -> Embedder:
    return Embedder.from_settings(Settings(_env_file=None))


@pytest.fixture(scope="module")
def reranker() -> Reranker:
    return Reranker.from_settings(Settings(_env_file=None))


def raw(key: str, vendor: str, date: str, total: str, words: list[str]) -> dict[str, Any]:
    ent = {"company": vendor, "date": date, "address": "", "total": total}
    return {"key": key, "split": "test", "entities": ent, "words": [vendor, *words]}


ROWS = [
    raw("H1", "AIK HUAT HARDWARE", "12/03/2018", "310.00", ["DULUX PAINT 5L", "WALL SCREWS"]),
    raw("H2", "WAHIN HARDWARE SDN BHD", "02/04/2018", "280.00", ["CEMENT 50KG", "PVC PIPE"]),
    raw("S1", "SANYU STATIONERY SHOP", "15/01/2018", "220.00", ["A4 PAPER 10 REAMS", "INK"]),
    raw("R1", "RESTORAN WAN SHENG", "20/03/2018", "180.00", ["NASI LEMAK X20", "TEH TARIK"]),
    raw("P1", "AA PHARMACY", "05/05/2018", "160.00", ["PANADOL", "VITAMIN C"]),
    raw("L1", "MR D.I.Y. (M) SDN BHD", "12/03/2018", "9.00", ["DULUX PAINT 1L"]),
    raw("L2", "MR D.I.Y. (M) SDN BHD", "13/03/2018", "8.00", ["SCREWS"]),
    raw("L3", "99 SPEED MART S/B", "14/03/2018", "7.00", ["NASI"]),
    raw("L4", "99 SPEED MART S/B", "15/03/2018", "6.00", ["INK"]),
    raw("L5", "99 SPEED MART S/B", "16/03/2018", "5.00", ["PAPER"]),
]


@pytest.fixture(scope="module")
def retriever(
    embedder: Embedder, reranker: Reranker, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[Retriever]:
    tmp = tmp_path_factory.mktemp("retrieve")
    conn = store.connect(tmp / "db.sqlite")
    store.upsert_records(conn, [Record.from_raw(r) for r in ROWS])
    store.mark_high_value(conn, 50)  # threshold 83.5 -> H1, H2, S1, R1, P1
    index.sync(conn, tmp / "q", embedder)
    with closing(index.open_qdrant(tmp / "q")) as client:
        yield Retriever(Settings(_env_file=None), conn, client, embedder, reranker)
    conn.close()


def test_reranker_identity(reranker: Reranker) -> None:
    s = Settings(_env_file=None)
    assert (reranker.model_name, reranker.revision) == (s.rerank_model, s.rerank_revision)
    assert reranker._model.max_seq_length == RERANK_MAX_LENGTH
    assert next(reranker._model.parameters()).dtype == torch.float32


def test_reranker_prefers_the_relevant_document(reranker: Reranker) -> None:
    a, b = reranker.score(
        "how much did I spend on paint?",
        ["Vendor: AIK HUAT HARDWARE\nDULUX PAINT 5L", "Vendor: RESTORAN WAN SHENG\nNASI LEMAK"],
    )
    assert a > b


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("how much did I spend on paint and screws?", "H1"),
        ("cement and pipes purchase", "H2"),
        ("printer paper and ink", "S1"),
        ("nasi lemak lunch for the team", "R1"),
        ("medicine from the pharmacy", "P1"),
    ],
)
def test_semantic_question_ranks_right_receipt_first(
    retriever: Retriever, question: str, expected: str
) -> None:
    res = retriever.retrieve(question)
    assert res.hits[0].record.id == expected
    assert res.hits[0].rerank_score is not None
    assert res.candidates == 5
    assert {h.record.id for h in res.hits} <= {"H1", "H2", "S1", "R1", "P1"}  # never low-value


def test_filters_with_real_models(retriever: Retriever) -> None:
    res = retriever.retrieve("receipts in March 2018")
    assert res.allowed == 2
    assert {h.record.id for h in res.hits} == {"H1", "R1"}
    res = retriever.retrieve("what did I spend at Wahin Hardware?")
    assert [h.record.id for h in res.hits] == ["H2"]


def test_below_threshold_vendor_returns_nothing(retriever: Retriever) -> None:
    for q in ["paint from MR DIY", "nasi from 99 speed mart", "receipts over RM 1000"]:
        res = retriever.retrieve(q)
        assert (res.allowed, res.hits) == (0, []), q


def test_stage_timings_are_recorded(retriever: Retriever) -> None:
    res = retriever.retrieve("paint")
    assert set(res.timings_ms) == {"filters", "embed", "dense", "bm25", "fuse", "rerank"}
    assert all(v >= 0 for v in res.timings_ms.values())
    assert isinstance(retriever.conn, sqlite3.Connection)
