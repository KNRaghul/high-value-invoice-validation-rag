"""HTTP contract details that the main API tests leave open.

Nullable source dates, JSON-only request bodies, the Prometheus exposition format, the degraded
/health body for the OpenAI-compatible backend, the exact /ingest response fields, the published
OpenAPI document, and the request id on error responses.

Same setup as test_api.py: real SQLite and real embedded Qdrant in a temp folder, with small
deterministic stand-ins for the models (bag-of-words embedder, no reranker, scripted LLM).
"""

import hashlib
import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from prometheus_client import CONTENT_TYPE_LATEST
from prometheus_client.parser import text_string_to_metric_families

from invoice_rag import index, pipeline, store
from invoice_rag.api import MAX_INGEST_ROWS, MAX_QUESTION_CHARS, create_app
from invoice_rag.config import Settings
from invoice_rag.llm import LLMError, Message
from invoice_rag.metrics import _SECONDS
from invoice_rag.records import Record

# --- Stand-in models -----------------------------------------------------------------------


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

    def __init__(self, models: list[str] | Exception | None = None) -> None:
        self._models = ["qwen3:4b", "qwen3:1.7b"] if models is None else models
        self.calls: list[str] = []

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
        if isinstance(self._models, Exception):
            raise self._models
        return self._models

    def close(self) -> None:
        pass


# --- Fixtures --------------------------------------------------------------------------------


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


@pytest.fixture
def indexed(tmp_path: Path) -> Settings:
    s = Settings(
        _env_file=None,
        db_path=tmp_path / "invoices.db",
        qdrant_path=tmp_path / "qdrant",
        high_value_percentile=50,  # threshold 79.5 -> H1, H2, S1, R1
    )
    with closing(store.connect(s.db_path)) as conn:
        store.upsert_records(conn, [Record.from_raw(r) for r in ROWS])
        store.mark_high_value(conn, s.high_value_percentile)
        index.sync(conn, s.qdrant_path, BagEmbedder())
    return s


def make_client(s: Settings, llm: FakeLLM) -> TestClient:
    def build(s: Settings) -> pipeline.Components:
        return pipeline.open_components(s, BagEmbedder(), None, llm)

    return TestClient(create_app(s, build=build))


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def client(indexed: Settings, llm: FakeLLM) -> Iterator[TestClient]:
    with make_client(indexed, llm) as c:
        yield c


def stored_records(s: Settings) -> int:
    with closing(sqlite3.connect(s.db_path)) as conn:
        (n,) = conn.execute("SELECT COUNT(*) FROM records").fetchone()
    return int(n)


# --- /query sources ------------------------------------------------------------------------


def test_source_date_may_be_null(client: TestClient) -> None:
    """AC-2: a cited receipt with an unparseable date is a 200 with date null, not a 500."""
    undated = raw("U1", "UNDATED TRADING", "500.00", ["GENERATOR"])
    undated["entities"]["date"] = "N/A"  # unparseable -> Record.date is None
    assert client.post("/ingest", json=[undated]).status_code == 200  # P50 -> 150: U1 high-value
    r = client.post("/query", json={"question": "generator from UNDATED TRADING"})
    assert r.status_code == 200, r.text
    assert r.json()["sources"] == [
        {
            "record_id": "U1",
            "vendor": "UNDATED TRADING",
            "date": None,
            "total": 500.0,
            "currency": "MYR",
        }
    ]


# --- JSON-only bodies ----------------------------------------------------------------------


@pytest.mark.parametrize("path", ["/ingest", "/query"])
@pytest.mark.parametrize(
    "content_type",
    [None, "text/plain", "application/x-www-form-urlencoded", "multipart/form-data; boundary=x"],
)
def test_only_json_bodies_are_accepted(
    client: TestClient, indexed: Settings, llm: FakeLLM, path: str, content_type: str | None
) -> None:
    """AC-4: a valid JSON body without a JSON content type is refused. Browsers send these
    cross-site without a CORS preflight, so a web page cannot POST receipts to the local API."""
    payload: Any = (
        [raw("CS1", "CROSS SITE TRADING", "900.00", ["X"])]
        if path == "/ingest"
        else {"question": "paint screws"}
    )
    headers = {} if content_type is None else {"content-type": content_type}
    r = client.post(path, content=json.dumps(payload).encode(), headers=headers)
    assert r.status_code == 422, r.text
    assert llm.calls == []
    assert stored_records(indexed) == len(ROWS)


# --- /metrics exposition -------------------------------------------------------------------


def test_metrics_exposition_parses(client: TestClient) -> None:
    """AC-5: valid Prometheus text, the exact content type, every family with its type, rows
    (not requests) counted by ingested_rows, every counted request also timed, and the buckets."""
    client.post(
        "/ingest",
        json=[
            raw("N1", "KEDAI BESI TERBAIK", "999.00", ["X"]),
            raw("N2", "KEDAI MURAH", "1.00", ["Y"]),
        ],
    )
    client.post("/query", json={"question": "paint screws"})
    client.get("/health")
    r = client.get("/metrics")
    assert r.headers["content-type"] == CONTENT_TYPE_LATEST
    fams = {f.name: f for f in text_string_to_metric_families(r.text)}  # raises on bad syntax
    # The parser yields counters' and histograms' _created samples as separate gauge families.
    ours = [n for n in fams if n.startswith("invoice_rag_") and not n.endswith("_created")]
    assert {n: fams[n].type for n in ours} == {
        "invoice_rag_http_requests": "counter",
        "invoice_rag_http_request_duration_seconds": "histogram",
        "invoice_rag_queries": "counter",
        "invoice_rag_stage_duration_seconds": "histogram",
        "invoice_rag_ingested_rows": "counter",
        "invoice_rag_worker_jobs": "gauge",
        "invoice_rag_records": "gauge",
        "invoice_rag_high_value_records": "gauge",
        "invoice_rag_indexed_vectors": "gauge",
    }
    rows = fams["invoice_rag_ingested_rows"].samples
    assert [s.value for s in rows if s.name.endswith("_total")] == [2.0]

    counted: dict[str, float] = {}
    for s in fams["invoice_rag_http_requests"].samples:
        if s.name.endswith("_total"):
            counted[s.labels["route"]] = counted.get(s.labels["route"], 0.0) + s.value
    latency = fams["invoice_rag_http_request_duration_seconds"].samples
    timed = {s.labels["route"]: s.value for s in latency if s.name.endswith("_count")}
    assert timed == counted == {"/ingest": 1.0, "/query": 1.0, "/health": 1.0}
    les = sorted({float(s.labels["le"]) for s in latency if s.name.endswith("_bucket")})
    assert les == [*map(float, _SECONDS), float("inf")]


# --- /health -------------------------------------------------------------------------------


def test_health_reports_the_backend_and_the_error_when_unreachable(indexed: Settings) -> None:
    """AC-6: the degraded body is fully pinned for the OpenAI-compatible backend."""
    s = indexed.model_copy(update={"llm_backend": "openai"})
    with make_client(s, FakeLLM(models=LLMError("ConnectError calling /v1/models: refused"))) as c:
        r = c.get("/health")
    assert r.status_code == 503
    assert r.json() == {
        "status": "degraded",
        "records": 8,
        "high_value": 4,
        "indexed": 4,
        "threshold": 79.5,
        "index_ready": True,
        "llm": {
            "backend": "openai",
            "reachable": False,
            "models_missing": ["qwen3:4b", "qwen3:1.7b"],
            "error": "ConnectError calling /v1/models: refused",
        },
    }


# --- /ingest response ----------------------------------------------------------------------


def test_ingest_response_fields_and_types(client: TestClient) -> None:
    """AC-7: exactly the IngestResponse fields, with JSON types (ints are not bools)."""
    r = client.post("/ingest", json=[raw("N1", "KEDAI BESI TERBAIK", "999.00", ["GENERATOR"])])
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/json"
    body = r.json()
    ints = {
        "received",
        "upserted",
        "high_value",
        "embedded",
        "vectors_deleted",
        "fts_upserted",
        "fts_deleted",
    }
    floats = {"threshold", "embed_seconds", "total_seconds"}
    assert set(body) == {"request_id"} | ints | floats
    assert type(body["request_id"]) is str
    assert all(type(body[k]) is int for k in ints)
    assert all(type(body[k]) in (int, float) for k in floats)
    assert (body["fts_upserted"], body["fts_deleted"]) == (1, 0)


# --- OpenAPI -------------------------------------------------------------------------------


def test_openapi_contract(client: TestClient) -> None:
    """AC-9: targeted pins on the published schema (not a whole-document snapshot)."""
    doc = client.get("/openapi.json").json()
    assert {p: sorted(ops) for p, ops in doc["paths"].items()} == {
        "/query": ["post"],
        "/ingest": ["post"],
        "/health": ["get"],
        "/metrics": ["get"],
    }

    def ok(path: str) -> Any:
        return doc["paths"][path]["post"]["responses"]["200"]["content"]["application/json"][
            "schema"
        ]

    assert ok("/query") == {"$ref": "#/components/schemas/QueryResponse"}
    assert ok("/ingest") == {"$ref": "#/components/schemas/IngestResponse"}
    body = doc["paths"]["/ingest"]["post"]["requestBody"]["content"]["application/json"]["schema"]
    assert (body["minItems"], body["maxItems"]) == (1, MAX_INGEST_ROWS)
    assert body["items"] == {"$ref": "#/components/schemas/IngestRow"}

    sch = doc["components"]["schemas"]
    q = sch["QueryRequest"]
    assert q["additionalProperties"] is False and q["required"] == ["question"]
    question = q["properties"]["question"]
    assert (question["minLength"], question["maxLength"]) == (1, MAX_QUESTION_CHARS)
    assert sch["QueryResponse"]["properties"]["status"]["enum"] == [
        "answered",
        "not_found",
        "could_not_verify",
        "llm_error",
    ]
    assert set(sch["QueryResponse"]["required"]) == {
        "request_id",
        "status",
        "answer",
        "citations",
        "found",
        "sources",
        "attempts",
        "timings_ms",
    }
    assert set(sch["IngestResponse"]["required"]) == {
        "request_id",
        "received",
        "upserted",
        "threshold",
        "high_value",
        "embedded",
        "vectors_deleted",
        "fts_upserted",
        "fts_deleted",
        "embed_seconds",
        "total_seconds",
    }
    row = sch["IngestRow"]
    assert row["additionalProperties"] is False
    assert set(row["required"]) == {"key", "entities", "words"}
    assert row["properties"]["key"]["pattern"] == "^[A-Za-z][A-Za-z0-9_-]{0,63}$"


# --- Error responses -----------------------------------------------------------------------


def test_error_responses_keep_the_request_id(client: TestClient) -> None:
    """AC-10: 422 carries the request id in the body and the header; 404 and 405 keep the
    framework's shapes and still get the header from the middleware."""
    h = {"X-Request-ID": "err-1"}
    r = client.post("/query", json={"question": ""}, headers=h)
    assert (r.status_code, r.json()["request_id"], r.headers["x-request-id"]) == (
        422,
        "err-1",
        "err-1",
    )
    r = client.get("/nope", headers=h)
    assert (r.status_code, r.json(), r.headers["x-request-id"]) == (
        404,
        {"detail": "Not Found"},
        "err-1",
    )
    r = client.get("/query", headers=h)
    assert (r.status_code, r.headers["allow"], r.headers["x-request-id"]) == (405, "POST", "err-1")
