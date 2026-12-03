import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from invoice_rag import cli, store
from invoice_rag.records import Record


def raw(
    key: str,
    total: str,
    company: str = "ACME TRADING SDN BHD",
    date: str = "25/12/2018",
    address: str = "1 JALAN SATU, 81100 JOHOR BAHRU",
) -> dict[str, Any]:
    return {
        "key": key,
        "split": "train",
        "entities": {"company": company, "date": date, "address": address, "total": total},
        "words": [company, "  TOTAL   ", total],
    }


@pytest.fixture
def conn() -> Iterator[sqlite3.Connection]:
    c = store.connect(Path(":memory:"))
    yield c
    c.close()


# --- Record and serialisation -------------------------------------------------------------


def test_from_raw_normalises_fields() -> None:
    r = Record.from_raw(raw("X1", "RM 1,007.50", date="4/22/2018", address=""))
    assert r.id == "X1"
    assert r.vendor == "ACME TRADING SDN BHD"
    assert (r.date, r.raw_date) == ("2018-04-22", "4/22/2018")
    assert (r.total, r.raw_total) == (1007.5, "RM 1,007.50")
    assert r.address is None
    assert r.currency == "MYR"
    assert r.line_items == []
    assert r.source_file == "X1.jpg"
    assert r.ocr_text == "ACME TRADING SDN BHD\nTOTAL\nRM 1,007.50"


def test_serialise_exact_text() -> None:
    r = Record.from_raw(raw("X1", "9.5"))
    assert r.serialise() == (
        "Vendor: ACME TRADING SDN BHD | Date: 2018-12-25 | Total: MYR 9.50 | "
        "Address: 1 JALAN SATU, 81100 JOHOR BAHRU\n"
        "ACME TRADING SDN BHD\nTOTAL\n9.5"
    )


def test_serialise_unknown_fields() -> None:
    r = Record.from_raw(raw("X1", "", date="??", address=""))
    assert r.serialise().startswith(
        "Vendor: ACME TRADING SDN BHD | Date: unknown | Total: unknown | Address: unknown\n"
    )


def test_content_hash_is_stable_and_sensitive() -> None:
    a = Record.from_raw(raw("X1", "9.00"))
    assert a.content_hash() == Record.from_raw(raw("X1", "9.00")).content_hash()
    assert len(a.content_hash()) == 64
    assert a.content_hash() != Record.from_raw(raw("X1", "9.01")).content_hash()
    assert a.content_hash() != Record.from_raw(raw("X1", "9.00", company="OTHER")).content_hash()


# --- Threshold maths (hand-computed) ------------------------------------------------------


@pytest.mark.parametrize(
    ("totals", "pct", "expected"),
    [
        ([1, 2, 3, 4, 5], 75, 4.0),  # pos = 4 * 0.75 = 3 -> vals[3]
        ([10, 20], 50, 15.0),  # pos = 0.5 -> 10 + 0.5 * 10
        ([1, 2, 3, 4], 75, 3.25),  # pos = 2.25 -> 3 + 0.25 * 1
        ([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 90, 9.1),  # pos = 8.1 -> 9 + 0.1 * 1
        ([5, 1, 4, 2, 3], 75, 4.0),  # input order does not matter
        ([7], 75, 7.0),  # single value
        ([None, 1, None, 2, 3, 4, 5], 75, 4.0),  # nulls excluded
        ([-6.42, 1, 2, 3], 75, 2.25),  # negatives stay in the population: pos = 2.25
    ],
)
def test_compute_threshold(totals: list[float | None], pct: float, expected: float) -> None:
    assert store.compute_threshold(totals, pct) == pytest.approx(expected)


@pytest.mark.parametrize("pct", [0, 100, -1, 150])
def test_compute_threshold_rejects_bad_percentile(pct: float) -> None:
    with pytest.raises(ValueError, match="percentile"):
        store.compute_threshold([1, 2, 3], pct)


def test_compute_threshold_rejects_all_null() -> None:
    with pytest.raises(ValueError, match="no non-null totals"):
        store.compute_threshold([None, None], 75)


# --- Store and high-value filter ----------------------------------------------------------


def test_only_high_value_records_are_returned(conn: sqlite3.Connection) -> None:
    rows = [raw(f"X{i}", f"{i}.00") for i in range(1, 9)]  # totals 1..8
    rows += [raw("NULL", ""), raw("NEG", "-6.42")]
    store.upsert_records(conn, [Record.from_raw(r) for r in rows])
    # population: -6.42, 1..8 (9 values), pos = 8 * 0.75 = 6 -> 6.00
    threshold = store.mark_high_value(conn, 75)
    assert threshold == pytest.approx(6.0)
    ids = [r.id for r in store.high_value_records(conn)]
    assert ids == ["X6", "X7", "X8"]  # boundary is inclusive
    assert "NULL" not in ids and "NEG" not in ids
    meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
    assert float(meta["high_value_threshold"]) == pytest.approx(6.0)
    assert float(meta["high_value_percentile"]) == 75


def test_threshold_follows_configured_percentile(conn: sqlite3.Connection) -> None:
    store.upsert_records(conn, [Record.from_raw(raw(f"X{i}", f"{i}.00")) for i in range(1, 11)])
    assert store.mark_high_value(conn, 90) == pytest.approx(9.1)
    assert [r.id for r in store.high_value_records(conn)] == ["X10"]
    assert store.mark_high_value(conn, 50) == pytest.approx(5.5)
    assert len(store.high_value_records(conn)) == 5


def test_high_value_records_round_trip(conn: sqlite3.Connection) -> None:
    original = Record.from_raw(raw("X1", "RM 50.00", date="12-01-19"))
    store.upsert_records(conn, [original, Record.from_raw(raw("X0", "1.00"))])
    store.mark_high_value(conn, 75)
    assert store.high_value_records(conn) == [original]


def test_upsert_is_idempotent_and_updates_hash(conn: sqlite3.Connection) -> None:
    store.upsert_records(conn, [Record.from_raw(raw("X1", "9.00"))])
    store.upsert_records(conn, [Record.from_raw(raw("X1", "9.00"))])
    assert conn.execute("SELECT COUNT(*) FROM records").fetchone() == (1,)
    changed = Record.from_raw(raw("X1", "19.00"))
    store.upsert_records(conn, [changed])
    assert conn.execute("SELECT total, content_hash FROM records").fetchone() == (
        19.0,
        changed.content_hash(),
    )


def test_load_jsonl(tmp_path: Path) -> None:
    p = tmp_path / "x.jsonl"
    p.write_text(json.dumps(raw("X1", "9.00")) + "\n\n" + json.dumps(raw("X2", "$3.00")) + "\n")
    recs = store.load_jsonl(p, currency="SGD")
    assert [(r.id, r.total, r.currency) for r in recs] == [("X1", 9.0, "SGD"), ("X2", 3.0, "SGD")]


def test_cli_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    src = tmp_path / "raw.jsonl"
    src.write_text("".join(json.dumps(raw(f"X{i}", f"{i}.00")) + "\n" for i in range(1, 5)))
    db = tmp_path / "db" / "invoices.db"
    monkeypatch.setenv("RAG_RAW_JSONL", str(src))
    monkeypatch.setenv("RAG_DB_PATH", str(db))
    assert cli.main(["load"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["records"] == 4
    assert out["high_value"] == 1  # threshold 3.25 -> only X4
    assert out["threshold"] == 3.25
    with closing(sqlite3.connect(db)) as c:
        rev = c.execute("SELECT value FROM meta WHERE key = 'dataset_revision'").fetchone()
    assert rev is not None


def test_connect_closes_the_connection_when_the_file_is_not_a_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bad = tmp_path / "invoices.db"
    bad.write_bytes(b"this is not a sqlite database" * 100)
    opened: list[sqlite3.Connection] = []
    real_connect = sqlite3.connect

    def spy(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        conn: sqlite3.Connection = real_connect(*args, **kwargs)
        opened.append(conn)
        return conn

    monkeypatch.setattr(sqlite3, "connect", spy)  # store looks sqlite3.connect up at call time
    with pytest.raises(sqlite3.DatabaseError, match="not a database"):
        store.connect(bad)
    (conn,) = opened
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        conn.execute("SELECT 1")
