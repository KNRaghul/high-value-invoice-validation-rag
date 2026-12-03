"""Failure modes: what the API and the CLI do when a dependency breaks.

Ollama replying with invalid JSON or HTTP 500 (through the real OllamaClient over
httpx.MockTransport), a reranker crash, a corrupt SQLite file, a Qdrant folder held by another
client, SQLite locked by another writer, CLI usage errors, and a missing or malformed raw file.

SQLite and embedded Qdrant are real, in a temp folder; only the models are stand-ins (the same
bag-of-words embedder and scripted LLM as test_api.py, copied here so this file stands alone).
F1 and F2 were bugs found by these tests (pinned as strict xfails, then fixed in M6).
"""

import hashlib
import json
import logging
import re
import sqlite3
import threading
import typing
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from invoice_rag import cli, index, pipeline, store
from invoice_rag.answer import COULD_NOT_VERIFY, LLM_UNAVAILABLE, Result
from invoice_rag.api import QueryResponse, create_app
from invoice_rag.config import Settings
from invoice_rag.llm import Message
from invoice_rag.llm import make_client as make_llm_client
from invoice_rag.records import Record

# --- Stand-in models (copied from test_api.py) ---------------------------------------------


class BagEmbedder:
    dim = 64

    def __init__(self) -> None:
        self.model_name, self.revision, self.max_seq_length = "test/bag", "rev-a", 1024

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


class FakeLLM:
    """Answers with the first shown receipt's total, citing it."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.closed = False

    def chat_json(self, model: str, messages: list[Message], schema: dict[str, Any]) -> str:
        self.calls.append(model)
        prompt = messages[-1]["content"]
        rid = re.search(r"\[receipt id=(\w+)\]", prompt)
        total = re.search(r"Total: MYR ([\d.]+)", prompt)
        assert rid and total
        return json.dumps(
            {"answer": f"The total was {total[1]}.", "citations": [rid[1]], "found": True}
        )

    def models(self) -> list[str]:
        return ["qwen3:4b", "qwen3:1.7b"]

    def close(self) -> None:
        self.closed = True


# --- Fixtures ----------------------------------------------------------------------------------


def raw(key: str, vendor: str, total: str, words: list[str]) -> dict[str, Any]:
    ent = {"company": vendor, "date": "12/03/2018", "address": "", "total": total}
    return {"key": key, "split": "train", "entities": ent, "words": [vendor, *words]}


ROWS = [
    raw("H1", "AIK HUAT HARDWARE", "300.00", ["PAINT 4L", "SCREWS", "PAINT BRUSH"]),
    raw("H2", "WAHIN HARDWARE SDN BHD", "250.00", ["PAINT", "CEMENT BAG"]),
    raw("S1", "SANYU STATIONERY SHOP", "200.00", ["A4 PAPER", "PEN"]),
    raw("R1", "RESTORAN WAN SHENG", "150.00", ["NASI", "TEH O AIS"]),
    raw("L1", "MR D.I.Y. (M) SDN BHD", "9.00", ["PAINT", "SCREWS"]),
    raw("L2", "MR D.I.Y. (M) SDN BHD", "8.00", ["PAINT"]),
    raw("L3", "99 SPEED MART S/B", "7.00", ["NASI"]),
    raw("L4", "99 SPEED MART S/B", "6.00", ["PEN"]),
]
NEW = [raw("N1", "KEDAI BESI TERBAIK", "999.00", ["GENERATOR"])]


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        db_path=tmp_path / "invoices.db",
        qdrant_path=tmp_path / "qdrant",
        high_value_percentile=50,  # threshold 79.5 -> H1, H2, S1, R1
    )


@pytest.fixture
def indexed(settings: Settings) -> Settings:
    with closing(store.connect(settings.db_path)) as conn:
        store.upsert_records(conn, [Record.from_raw(r) for r in ROWS])
        store.mark_high_value(conn, settings.high_value_percentile)
        index.sync(conn, settings.qdrant_path, BagEmbedder())
    return settings


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM()


def make_client(s: Settings, llm: FakeLLM) -> TestClient:
    def build(s: Settings) -> pipeline.Components:
        return pipeline.open_components(s, BagEmbedder(), None, llm)

    return TestClient(create_app(s, build=build))


def _workers() -> list[str]:
    return [t.name for t in threading.enumerate() if t.name.startswith("rag-worker")]


# --- Ollama failures through /query (real OllamaClient over httpx.MockTransport) ----------------

Reply = tuple[int, Any] | Exception
BAD_JSON: Reply = (200, {"message": {"content": '{"answer": "The total was'}})  # cut off
GOOD: Reply = (
    200,
    {
        "message": {
            "content": json.dumps(
                {"answer": "The total was 300.00.", "citations": ["H1"], "found": True}
            )
        }
    },
)
HTTP_500: Reply = (500, "model runner crashed")


def ollama(replies: list[Reply]) -> tuple[httpx.MockTransport, list[tuple[str, str]]]:
    """A scripted Ollama server: /api/tags always lists both models; each /api/chat call takes
    the next reply (a (status, body) pair, or an exception raised as a transport error)."""
    chats: list[tuple[str, str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/tags":
            return httpx.Response(
                200, json={"models": [{"name": "qwen3:4b"}, {"name": "qwen3:1.7b"}]}
            )
        chats.append((req.url.path, json.loads(req.content)["model"]))
        r = replies.pop(0)
        if isinstance(r, Exception):
            raise r
        status, body = r
        if isinstance(body, str):
            return httpx.Response(status, text=body)
        return httpx.Response(status, json=body)

    return httpx.MockTransport(handler), chats


@pytest.mark.parametrize(
    ("replies", "status", "answer"),
    [
        pytest.param([BAD_JSON, BAD_JSON], "could_not_verify", COULD_NOT_VERIFY, id="json-twice"),
        pytest.param([HTTP_500, HTTP_500], "llm_error", LLM_UNAVAILABLE, id="500-twice"),
        # The status reflects the LAST attempt: the model was reached, so could_not_verify ...
        pytest.param([HTTP_500, BAD_JSON], "could_not_verify", COULD_NOT_VERIFY, id="500-json"),
        # ... and the other way round, llm_error.
        pytest.param([BAD_JSON, HTTP_500], "llm_error", LLM_UNAVAILABLE, id="json-500"),
        pytest.param(
            [httpx.ReadTimeout("slow"), GOOD], "answered", "The total was 300.00.", id="timeout-ok"
        ),
    ],
)
def test_ollama_failures_through_query(
    indexed: Settings, replies: list[Reply], status: str, answer: str
) -> None:
    transport, chats = ollama(list(replies))

    def build(s: Settings) -> pipeline.Components:
        return pipeline.open_components(s, BagEmbedder(), None, make_llm_client(s, transport))

    with TestClient(create_app(indexed, build=build)) as c:
        r = c.post("/query", json={"question": "paint screws"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert (body["status"], body["answer"], body["attempts"]) == (status, answer, 2)
        if status == "answered":
            assert (body["found"], body["citations"]) == (True, ["H1"])
        else:
            assert (body["found"], body["citations"], body["sources"]) == (False, [], [])
        assert chats == [("/api/chat", "qwen3:4b")] * 2  # one retry, never a third call
        assert f'invoice_rag_queries_total{{status="{status}"}} 1.0' in c.get("/metrics").text


def test_api_status_values_match_the_pipeline() -> None:
    """Every status answer_question can return is a valid /query response status."""
    api = typing.get_args(QueryResponse.model_fields["status"].annotation)
    assert set(api) == set(typing.get_args(typing.get_type_hints(Result)["status"]))


# --- A reranker crash during /query ------------------------------------------------------------


class BrokenReranker:
    def __init__(self) -> None:
        self.broken = True

    def score(self, query: str, texts: list[str]) -> list[float]:
        if self.broken:
            raise RuntimeError("reranker crashed")
        return [0.0] * len(texts)


def test_reranker_crash_is_500_and_the_worker_survives(
    indexed: Settings, llm: FakeLLM, caplog: pytest.LogCaptureFixture
) -> None:
    reranker = BrokenReranker()

    def build(s: Settings) -> pipeline.Components:
        return pipeline.open_components(s, BagEmbedder(), reranker, llm)

    with caplog.at_level(logging.INFO), TestClient(create_app(indexed, build=build)) as c:
        r = c.post("/query", json={"question": "paint screws"}, headers={"X-Request-ID": "rr-1"})
        assert r.status_code == 500
        assert r.json() == {"detail": "internal error", "request_id": "rr-1"}
        assert llm.calls == []  # failed before the model
        (err,) = [x for x in caplog.records if x.getMessage() == "unhandled error"]
        assert err.levelno == logging.ERROR and vars(err)["request_id"] == "rr-1"
        assert err.exc_info is not None and "reranker crashed" in str(err.exc_info[1])
        text = c.get("/metrics").text
        assert "invoice_rag_worker_jobs 0.0" in text  # the failed job left the gauge
        assert 'route="/query",status="500"} 1.0' in text
        assert "invoice_rag_queries_total{" not in text  # a crash is not a query result
        reranker.broken = False
        assert c.post("/query", json={"question": "paint screws"}).json()["status"] == "answered"


# --- Startup with a corrupt SQLite file or a Qdrant folder held elsewhere --------------------


def test_corrupt_sqlite_file_fails_startup_cleanly(settings: Settings, llm: FakeLLM) -> None:
    settings.db_path.write_bytes(b"not a sqlite database " * 200)
    with (
        pytest.raises(sqlite3.DatabaseError, match="not a database") as failed,
        make_client(settings, llm),
    ):
        pass
    # `failed` holds the traceback, so the startup frame (and an executor it failed to shut
    # down) stays alive: a leaked worker thread cannot exit on garbage collection first.
    assert failed.type is sqlite3.DatabaseError
    assert _workers() == []
    index.open_qdrant(settings.qdrant_path).close()  # Qdrant was never locked


def test_qdrant_folder_held_elsewhere_fails_startup_cleanly(
    indexed: Settings, llm: FakeLLM
) -> None:
    holder = index.open_qdrant(indexed.qdrant_path)
    try:
        with (
            pytest.raises(RuntimeError, match="already accessed") as failed,
            make_client(indexed, llm),
        ):
            pass
    finally:
        holder.close()
    assert failed.type is RuntimeError
    assert llm.closed and _workers() == []


# --- SQLite locked by another writer (bugs awaiting a fix) ----------------------------------


def _short_busy(llm: FakeLLM, embedder: BagEmbedder) -> Callable[[Settings], pipeline.Components]:
    """Same components, with SQLite's 5 s busy timeout cut to 0.1 s (runs on the worker)."""

    def build(s: Settings) -> pipeline.Components:
        c = pipeline.open_components(s, embedder, None, llm)
        c.conn.execute("PRAGMA busy_timeout = 100")
        return c

    return build


def test_failed_write_under_a_lock_does_not_keep_the_database_locked(indexed: Settings) -> None:
    with (
        closing(sqlite3.connect(indexed.db_path, isolation_level=None, timeout=0.5)) as other,
        TestClient(create_app(indexed, build=_short_busy(FakeLLM(), BagEmbedder()))) as c,
    ):
        other.execute("BEGIN IMMEDIATE")  # e.g. `invoice-rag load` or a DB browser writing
        assert c.post("/ingest", json=NEW).status_code == 500  # database is locked
        other.execute("ROLLBACK")
        assert c.post("/query", json={"question": "paint screws"}).json()["status"] == "answered"
        other.execute("BEGIN IMMEDIATE")
        other.execute("UPDATE meta SET value = value WHERE key = 'high_value_threshold'")
        other.execute("COMMIT")  # today: sqlite3.OperationalError: database is locked


class LockingEmbedder(BagEmbedder):
    """Another writer takes an exclusive SQLite lock while the ingest is embedding."""

    def __init__(self, db: Path) -> None:
        super().__init__()
        self.other = sqlite3.connect(db, isolation_level=None, check_same_thread=False)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.other.execute("BEGIN EXCLUSIVE")
        return super().embed_documents(texts)


def test_lock_during_ingest_reopen_self_heals(indexed: Settings) -> None:
    emb = LockingEmbedder(indexed.db_path)
    try:
        with TestClient(create_app(indexed, build=_short_busy(FakeLLM(), emb))) as c:
            # Setup check: the ingest must really hit the locked database.
            ingest = c.post("/ingest", json=NEW)  # FTS write + reopen locked
            if ingest.status_code != 500:
                pytest.fail(f"setup: ingest should fail on the locked database: {ingest.text}")
            emb.other.execute("ROLLBACK")
            r = c.post("/query", json={"question": "generator from KEDAI BESI TERBAIK"})
            assert r.status_code == 200, r.text  # today: 503 "no vector index yet", every time
            assert r.json()["citations"] == ["N1"]
            assert c.get("/health").json()["status"] == "ok"
    finally:
        emb.other.close()


# --- CLI ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("cmd", ["search", "ask"])
def test_cli_without_index_raises_and_closes(
    cmd: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)  # no stray .env
    monkeypatch.setenv("RAG_DB_PATH", str(tmp_path / "invoices.db"))
    monkeypatch.setenv("RAG_QDRANT_PATH", str(tmp_path / "qdrant"))
    llm, built = FakeLLM(), []

    def build(s: Settings) -> pipeline.Components:
        built.append(pipeline.open_components(s, BagEmbedder(), None, llm))
        return built[-1]

    monkeypatch.setattr(pipeline, "build_components", build)
    with pytest.raises(pipeline.IndexNotReady):
        cli.main([cmd, "paint"])
    assert capsys.readouterr().out == ""
    (comps,) = built
    assert llm.closed and comps.client is None
    with pytest.raises(sqlite3.ProgrammingError):
        comps.conn.execute("SELECT 1")
    index.open_qdrant(tmp_path / "qdrant").close()  # lock released


@pytest.mark.parametrize("argv", [[], ["search"], ["ask"], ["frobnicate"]])
def test_cli_usage_errors_exit_2_without_loading_models(
    argv: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def never(*args: Any) -> Any:
        raise AssertionError("a usage error must not read settings or load models")

    monkeypatch.setattr(cli, "Settings", never)
    monkeypatch.setattr(pipeline, "build_components", never)
    monkeypatch.setattr(pipeline, "index_all", never)
    monkeypatch.setattr(pipeline, "load", never)
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    assert e.value.code == 2
    out = capsys.readouterr()
    assert out.out == "" and "usage: invoice-rag" in out.err


def test_cli_load_missing_raw_file_creates_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    db = tmp_path / "db" / "invoices.db"
    monkeypatch.setenv("RAG_RAW_JSONL", str(tmp_path / "missing.jsonl"))
    monkeypatch.setenv("RAG_DB_PATH", str(db))
    with pytest.raises(FileNotFoundError):
        cli.main(["load"])
    assert not db.parent.exists()


@pytest.mark.parametrize("bad_first", [True, False], ids=["bad-first", "bad-last"])
@pytest.mark.parametrize(
    ("bad", "exc"),
    [
        pytest.param('{"key": "Z9", "split": "train"', json.JSONDecodeError, id="truncated"),
        pytest.param(
            json.dumps({"key": "Z9", "split": "train", "words": []}), KeyError, id="no-entities"
        ),
    ],
)
def test_cli_load_malformed_line_changes_nothing(
    bad: str,
    exc: type[Exception],
    bad_first: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    src, db = tmp_path / "raw.jsonl", tmp_path / "invoices.db"
    monkeypatch.setenv("RAG_RAW_JSONL", str(src))
    monkeypatch.setenv("RAG_DB_PATH", str(db))
    src.write_text("".join(json.dumps(r) + "\n" for r in ROWS[:4]))
    assert cli.main(["load"]) == 0
    good = [json.dumps(r) for r in ROWS[4:]]
    lines = [bad, *good] if bad_first else [*good, bad]
    src.write_text("".join(line + "\n" for line in lines))
    with pytest.raises(exc):
        cli.main(["load"])
    with closing(sqlite3.connect(db)) as conn:
        assert {i for (i,) in conn.execute("SELECT id FROM records")} == {"H1", "H2", "S1", "R1"}
