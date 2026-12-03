"""The API with the real models and real Ollama, in-process and as a real uvicorn server.

Needs a running Ollama with qwen3:4b and qwen3:1.7b. Run with: pytest -m integration
"""

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from invoice_rag import index
from invoice_rag.api import create_app
from invoice_rag.config import Settings

pytestmark = pytest.mark.integration


def raw(key: str, vendor: str, date: str, total: str, words: list[str]) -> dict[str, Any]:
    ent = {"company": vendor, "date": date, "address": "", "total": total}
    return {"key": key, "split": "test", "entities": ent, "words": [vendor, *words]}


ROWS = [
    raw("H1", "AIK HUAT HARDWARE", "12/03/2018", "310.00", ["DULUX PAINT 5L 250.00", "SCREWS"]),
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


def env_for(tmp: Path) -> dict[str, str]:
    return {
        "RAG_DB_PATH": str(tmp / "invoices.db"),
        "RAG_QDRANT_PATH": str(tmp / "qdrant"),
        "RAG_HIGH_VALUE_PERCENTILE": "50",  # threshold 83.5 -> H1, H2, S1, R1, P1
        "HF_HUB_OFFLINE": "1",
    }


def test_in_process_with_real_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for k, v in env_for(tmp_path).items():
        monkeypatch.setenv(k, v)
    with TestClient(create_app()) as c:  # default build: real embedder + Ollama; no reranker
        h = c.get("/health")
        assert h.status_code == 503 and h.json()["index_ready"] is False
        assert h.json()["llm"] == {
            "backend": "ollama",
            "reachable": True,
            "models_missing": [],
            "error": None,
        }
        report = c.post("/ingest", json=ROWS).json()
        assert (report["received"], report["high_value"], report["embedded"]) == (10, 5, 5)
        assert c.get("/health").status_code == 200

        r = c.post("/query", json={"question": "How much did I pay at AIK HUAT HARDWARE?"})
        body = r.json()
        assert r.status_code == 200 and body["status"] == "answered", body
        assert body["citations"] == ["H1"]
        assert body["sources"][0]["vendor"] == "AIK HUAT HARDWARE"
        assert "310" in body["answer"]
        assert {"embed", "dense", "bm25", "llm"} <= set(body["timings_ms"])
        assert "rerank" not in body["timings_ms"]  # RAG_USE_RERANKER defaults to false

        low = c.post("/query", json={"question": "paint from MR DIY"}).json()
        assert (low["status"], low["attempts"]) == ("not_found", 0)
        metrics = c.get("/metrics").text
        assert 'invoice_rag_queries_total{status="answered"} 1.0' in metrics
        assert 'invoice_rag_stage_duration_seconds_count{stage="llm"} 1.0' in metrics
        assert 'stage="rerank"' not in metrics
    index.open_qdrant(tmp_path / "qdrant").close()  # lifespan released the lock


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_for(url: str, seconds: float) -> httpx.Response:
    deadline = time.monotonic() + seconds
    while True:
        try:
            return httpx.get(url, timeout=5)
        except httpx.TransportError:
            if time.monotonic() > deadline:
                raise
            time.sleep(1)


def test_real_uvicorn_server_shuts_down_gracefully(tmp_path: Path) -> None:
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    uvicorn = str(Path(sys.executable).with_name("uvicorn"))
    cmd = [uvicorn, "--factory", "invoice_rag.api:create_app", "--host", "127.0.0.1"]
    cmd += ["--port", str(port), "--workers", "1", "--timeout-graceful-shutdown", "330"]
    proc = subprocess.Popen(
        cmd,
        env={**os.environ, **env_for(tmp_path)},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert wait_for(f"{base}/health", 180).status_code == 503  # up, nothing indexed yet
        report = httpx.post(f"{base}/ingest", json=ROWS, timeout=300).json()
        assert report["embedded"] == 5
        assert httpx.get(f"{base}/health", timeout=10).status_code == 200

        answer: dict[str, Any] = {}

        def ask() -> None:
            r = httpx.post(
                f"{base}/query",
                json={"question": "What did I buy at SANYU STATIONERY SHOP?"},
                headers={"X-Request-ID": "graceful-1"},
                timeout=400,
            )
            answer.update(status_code=r.status_code, body=r.json())

        t = threading.Thread(target=ask)
        t.start()
        deadline = time.monotonic() + 60
        while "invoice_rag_worker_jobs 1.0" not in httpx.get(f"{base}/metrics").text:
            assert time.monotonic() < deadline, "query never reached the worker"
            time.sleep(0.2)
        proc.send_signal(signal.SIGTERM)  # while the query is running
        t.join(timeout=420)
        code = proc.wait(timeout=420)
    finally:
        if proc.poll() is None:
            proc.kill()
    stderr = proc.stderr.read() if proc.stderr else ""
    logs = [json.loads(line) for line in stderr.splitlines() if line.startswith("{")]

    assert answer["status_code"] == 200, answer
    assert answer["body"]["status"] == "answered" and answer["body"]["citations"] == ["S1"]
    # uvicorn shuts down gracefully, then re-raises the captured signal (uvicorn/server.py,
    # capture_signals), so the exit status reports SIGTERM rather than 0.
    assert code == -signal.SIGTERM
    assert any(rec["msg"] == "shutdown complete: Qdrant and SQLite closed" for rec in logs)
    done = [rec for rec in logs if rec["msg"] == "query complete"]
    assert done and done[0]["request_id"] == "graceful-1"
    assert all(rec["level"] != "ERROR" for rec in logs), [r for r in logs if r["level"] == "ERROR"]
    non_json = [line for line in stderr.splitlines() if line and not line.startswith("{")]
    assert non_json == [], non_json[:5]  # every stderr line is a JSON log record
    index.open_qdrant(tmp_path / "qdrant").close()  # lock released by the lifespan
    assert Settings(_env_file=None).llm_timeout_s == 300  # the 400 s client timeout covers it
