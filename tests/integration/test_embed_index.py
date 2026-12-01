"""Real Qwen3-Embedding-0.6B at the pinned revision: embedding contract and index sync.

Run with: pytest -m integration
"""

import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
import torch

from invoice_rag import index, store
from invoice_rag.config import Settings
from invoice_rag.embed import Embedder
from invoice_rag.records import Record

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def embedder() -> Embedder:
    return Embedder.from_settings(Settings(_env_file=None))


def test_model_identity(embedder: Embedder) -> None:
    s = Settings(_env_file=None)
    assert (embedder.model_name, embedder.revision) == (s.embed_model, s.embed_revision)
    assert embedder.dim == 1024
    assert embedder._model.max_seq_length == embedder.max_seq_length == 1024
    assert next(embedder._model.parameters()).dtype == torch.float32
    assert embedder.query_prompt.startswith("Instruct: ")


def test_vectors_are_normalised(embedder: Embedder) -> None:
    docs = np.asarray(embedder.embed_documents(["Vendor: A | Total: MYR 9.00", "short"]))
    query = np.asarray(embedder.embed_query("total from vendor A"))
    assert docs.shape == (2, 1024)
    assert np.allclose(np.linalg.norm(docs, axis=1), 1.0, atol=1e-5)
    assert np.isclose(np.linalg.norm(query), 1.0, atol=1e-5)


def test_query_gets_prompt_documents_do_not(embedder: Embedder) -> None:
    text = "What was the total at MR D.I.Y. on 2018-11-18?"
    (doc,) = embedder.embed_documents([text])
    query = embedder.embed_query(text)
    assert not np.allclose(doc, query, atol=1e-3)  # the prompt changes the query vector
    prompted = embedder._model.encode([embedder.query_prompt + text], normalize_embeddings=True)
    assert np.allclose(query, prompted[0], atol=1e-4)  # ...and it is exactly the query prompt
    plain = embedder._model.encode([text], normalize_embeddings=True)
    assert np.allclose(doc, plain[0], atol=1e-4)  # documents: no prompt at all


def test_input_is_capped_at_max_seq_length(embedder: Embedder) -> None:
    long_text = " ".join(f"ITEM{i} 9.90" for i in range(600))
    n_tokens = len(embedder._model.tokenizer(long_text)["input_ids"])
    assert n_tokens > 1024
    a, b = embedder.embed_documents([long_text, long_text + " EXTRA TAIL TEXT"])
    assert np.allclose(a, b, atol=1e-5)  # the tail beyond 1024 tokens is truncated away


def test_longest_receipt_fits_under_cap(embedder: Embedder) -> None:
    text = " ".join(f"ITEM{i} 9.90" for i in range(100))
    n_tokens = len(embedder._model.tokenizer(text)["input_ids"])
    assert 512 < n_tokens < 1024  # previously truncated at 512, now embedded in full
    a, b = embedder.embed_documents([text, text + " EXTRA TAIL TEXT"])
    assert not np.allclose(a, b, atol=1e-5)  # the tail now changes the vector


def test_relevant_receipt_ranks_first(embedder: Embedder) -> None:
    docs = [
        "Vendor: SANYU STATIONERY SHOP | Date: 2018-03-12 | Total: MYR 70.00\nA4 PAPER\nPEN",
        "Vendor: RESTORAN WAN SHENG | Date: 2018-03-12 | Total: MYR 80.00\nTEH O AIS\nNASI",
        "Vendor: AIK HUAT HARDWARE | Date: 2018-03-12 | Total: MYR 90.00\nPAINT\nSCREWS",
    ]
    d = np.asarray(embedder.embed_documents(docs))
    q = np.asarray(embedder.embed_query("how much did I spend on paint and screws?"))
    assert int(np.argmax(d @ q)) == 2


@pytest.fixture
def conn() -> Iterator[sqlite3.Connection]:
    c = store.connect(Path(":memory:"))
    rows = [
        {
            "key": f"R{i}",
            "split": "test",
            "entities": {"company": f"VENDOR {i}", "date": "01/02/2018", "address": "", "total": t},
            "words": [f"VENDOR {i}", f"TOTAL {t}"],
        }
        for i, t in enumerate(["5.00", "15.00", "25.00", "120.00", "300.00", "450.50"])
    ]
    store.upsert_records(c, [Record.from_raw(r) for r in rows])
    store.mark_high_value(c, 75)  # threshold 262.5 -> R4, R5
    yield c
    c.close()


def test_sync_with_real_model(conn: sqlite3.Connection, embedder: Embedder, tmp_path: Path) -> None:
    rep = index.sync(conn, tmp_path / "q", embedder)
    assert (rep.high_value, rep.embedded) == (2, 2)
    with closing(index.open_qdrant(tmp_path / "q")) as client:
        points = client.retrieve(index.COLLECTION, [index.point_id("R5")], with_vectors=True)
        stored = client.query_points(index.COLLECTION, embedder.embed_query("VENDOR 5"), limit=2)
        meta = index.indexed_vectors(client)
    vec = np.asarray(points[0].vector)
    assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-5)
    assert set(meta) == {"R4", "R5"}
    version = (embedder.model_name, embedder.revision, 1024)
    assert all(m[1:] == version for m in meta.values())
    assert stored.points[0].payload is not None
    assert stored.points[0].payload["record_id"] == "R5"
    assert index.sync(conn, tmp_path / "q", embedder).embedded == 0
