"""SQLite store for all parsed records, and the high-value filter.

Every record is stored; only those flagged ``is_high_value`` are ever handed to the indexers.
The threshold is the configured percentile of all non-null totals (linear interpolation, as
``numpy.percentile``). Null totals are excluded from the calculation and are never high-value.
Negative totals (3 credit notes in SROIE) are real amounts, so they stay in the population.
"""

import json
import math
import sqlite3
from collections.abc import Iterable
from pathlib import Path

from invoice_rag.records import Record

_COLUMNS = (
    "id, vendor, date, raw_date, address, total, raw_total, currency, line_items, "
    "ocr_text, source_file, split"
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS records (
    id TEXT PRIMARY KEY,
    vendor TEXT NOT NULL,
    date TEXT,
    raw_date TEXT NOT NULL,
    address TEXT,
    total REAL,
    raw_total TEXT NOT NULL,
    currency TEXT NOT NULL,
    line_items TEXT NOT NULL,
    ocr_text TEXT NOT NULL,
    source_file TEXT NOT NULL,
    split TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    is_high_value INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.executescript(SCHEMA)
    except BaseException:  # e.g. "file is not a database": do not leak the connection
        conn.close()
        raise
    return conn


def load_jsonl(path: Path, currency: str = "MYR") -> list[Record]:
    with path.open(encoding="utf-8") as f:
        return [Record.from_raw(json.loads(line), currency) for line in f if line.strip()]


def upsert_records(conn: sqlite3.Connection, records: Iterable[Record]) -> int:
    rows = [
        (
            r.id,
            r.vendor,
            r.date,
            r.raw_date,
            r.address,
            r.total,
            r.raw_total,
            r.currency,
            json.dumps(r.line_items),
            r.ocr_text,
            r.source_file,
            r.split,
            r.content_hash(),
        )
        for r in records
    ]
    conn.executemany(
        f"INSERT INTO records ({_COLUMNS}, content_hash) VALUES ({', '.join('?' * 13)}) "
        "ON CONFLICT(id) DO UPDATE SET "
        + ", ".join(f"{c} = excluded.{c}" for c in [*_COLUMNS.split(", "), "content_hash"][1:]),
        rows,
    )
    conn.commit()
    return len(rows)


def compute_threshold(totals: Iterable[float | None], percentile: float) -> float:
    """Linear-interpolated percentile of the non-null totals (same as numpy's default)."""
    if not 0 < percentile < 100:
        raise ValueError(f"percentile must be in (0, 100), got {percentile}")
    vals = sorted(t for t in totals if t is not None)
    if not vals:
        raise ValueError("no non-null totals to compute a threshold from")
    pos = (len(vals) - 1) * percentile / 100
    lo = math.floor(pos)
    hi = min(lo + 1, len(vals) - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)


def mark_high_value(conn: sqlite3.Connection, percentile: float) -> float:
    """Recompute the threshold over all stored records and flag records with total >= it."""
    threshold = compute_threshold(
        (t for (t,) in conn.execute("SELECT total FROM records")), percentile
    )
    conn.execute(
        "UPDATE records SET is_high_value = (total IS NOT NULL AND total >= ?)", (threshold,)
    )
    conn.executemany(
        "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
        [("high_value_threshold", repr(threshold)), ("high_value_percentile", repr(percentile))],
    )
    conn.commit()
    return threshold


def set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value))
    conn.commit()


def high_value_records(conn: sqlite3.Connection) -> list[Record]:
    """The only records that may be embedded or indexed."""
    cur = conn.execute(f"SELECT {_COLUMNS} FROM records WHERE is_high_value = 1 ORDER BY id")
    names = _COLUMNS.split(", ")
    out = []
    for row in cur:
        d = dict(zip(names, row, strict=True))
        d["line_items"] = json.loads(d["line_items"])
        out.append(Record(**d))
    return out


def get_records(conn: sqlite3.Connection, ids: list[str]) -> list[Record]:
    """Records for ``ids``, in the order given; unknown ids are skipped."""
    cur = conn.execute(
        f"SELECT {_COLUMNS} FROM records WHERE id IN ({', '.join('?' * len(ids))})", ids
    )
    names = _COLUMNS.split(", ")
    by_id = {}
    for row in cur:
        d = dict(zip(names, row, strict=True))
        d["line_items"] = json.loads(d["line_items"])
        by_id[d["id"]] = Record(**d)
    return [by_id[i] for i in ids if i in by_id]
