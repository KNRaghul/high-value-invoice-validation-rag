"""`invoice-rag load`, `index` and `search` end to end with the real models on a tiny dataset.

Run with: pytest -m integration
"""

import json
from pathlib import Path
from typing import Any

import pytest

from invoice_rag import cli

pytestmark = pytest.mark.integration


def raw(key: str, vendor: str, total: str, words: list[str]) -> dict[str, Any]:
    ent = {"company": vendor, "date": "12/03/2018", "address": "", "total": total}
    return {"key": key, "split": "test", "entities": ent, "words": [vendor, *words]}


def test_load_index_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = [
        raw("H1", "AIK HUAT HARDWARE", "310.00", ["DULUX PAINT 5L", "WALL SCREWS"]),
        raw("R1", "RESTORAN WAN SHENG", "180.00", ["NASI LEMAK X20", "TEH TARIK"]),
        raw("L1", "MR D.I.Y. (M) SDN BHD", "9.00", ["DULUX PAINT 1L"]),
        raw("L2", "99 SPEED MART S/B", "7.00", ["NASI"]),
    ]
    src = tmp_path / "raw.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setenv("RAG_RAW_JSONL", str(src))
    monkeypatch.setenv("RAG_DB_PATH", str(tmp_path / "invoices.db"))
    monkeypatch.setenv("RAG_QDRANT_PATH", str(tmp_path / "qdrant"))
    monkeypatch.setenv("RAG_HIGH_VALUE_PERCENTILE", "50")  # threshold 94.5 -> H1, R1

    assert cli.main(["load"]) == 0
    assert json.loads(capsys.readouterr().out)["high_value"] == 2

    assert cli.main(["index"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert (out["high_value"], out["embedded"], out["fts_upserted"]) == (2, 2, 2)
    assert cli.main(["index"]) == 0
    assert json.loads(capsys.readouterr().out)["embedded"] == 0

    assert cli.main(["search", "how much did I spend on paint?"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["hits"][0]["record_id"] == "H1"
    assert {h["record_id"] for h in out["hits"]} == {"H1", "R1"}
    assert out["allowed"] is None and out["candidates"] == 2

    assert cli.main(["search", "paint from MR DIY"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert (out["allowed"], out["hits"]) == (0, [])
    assert out["filters"]["vendors"] == ["MR D.I.Y. (M) SDN BHD"]


def test_ask_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = [
        raw("H1", "AIK HUAT HARDWARE", "310.00", ["DULUX PAINT 5L", "WALL SCREWS"]),
        raw("R1", "RESTORAN WAN SHENG", "180.00", ["NASI LEMAK X20", "TEH TARIK"]),
        raw("L1", "MR D.I.Y. (M) SDN BHD", "9.00", ["DULUX PAINT 1L"]),
        raw("L2", "99 SPEED MART S/B", "7.00", ["NASI"]),
    ]
    src = tmp_path / "raw.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setenv("RAG_RAW_JSONL", str(src))
    monkeypatch.setenv("RAG_DB_PATH", str(tmp_path / "invoices.db"))
    monkeypatch.setenv("RAG_QDRANT_PATH", str(tmp_path / "qdrant"))
    monkeypatch.setenv("RAG_HIGH_VALUE_PERCENTILE", "50")
    assert cli.main(["load"]) == 0 and cli.main(["index"]) == 0
    capsys.readouterr()
    assert cli.main(["ask", "How much did I pay at AIK HUAT HARDWARE?"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert (out["status"], out["citations"]) == ("answered", ["H1"]), out
    assert out["sources"][0]["total"] == 310.0
    assert set(out) >= {"problems", "queries", "retrieved", "timings_ms"}
