"""Recompute the README's data claims from the files on disk and print them as JSON.

    uv run python scripts/verify_claims.py                       # uses the configured data/
    uv run python scripts/verify_claims.py --tokens               # also token counts (tokenizer)

Every number printed here is computed from data/raw/sroie.jsonl and data/invoices.db; nothing is
copied from the README. VERIFICATION.md quotes this output.
"""

import argparse
import hashlib
import json
import logging
import statistics
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from typing import Any

from invoice_rag import store
from invoice_rag.config import Settings
from invoice_rag.records import Record


class _Count(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def data_claims(raw: Path, db: Path, percentile: float) -> dict[str, Any]:
    rows = [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines() if line]
    handler = _Count()
    log = logging.getLogger("invoice_rag.parsing")
    log.addHandler(handler)
    log.setLevel(logging.WARNING)
    records = [Record.from_raw(r) for r in rows]
    log.removeHandler(handler)
    totals = [r.total for r in records]
    with closing(store.connect(db)) as conn:
        high = conn.execute(
            "SELECT id, vendor, content_hash FROM records WHERE is_high_value = 1"
        ).fetchall()
        hashes = conn.execute("SELECT id, content_hash FROM records").fetchall()
    by_hash: dict[str, list[str]] = defaultdict(list)
    for i, h in hashes:
        by_hash[h].append(i)
    threshold = store.compute_threshold(totals, percentile)
    no_neg = [t for t in totals if t is None or t >= 0]
    threshold_no_neg = store.compute_threshold(no_neg, percentile)
    words = [r["words"] for r in rows]
    return {
        "raw_jsonl_sha256": hashlib.sha256(raw.read_bytes()).hexdigest(),
        "raw_jsonl_mb": round(raw.stat().st_size / 1e6, 2),
        "records": len(records),
        "splits": dict(Counter(r["split"] for r in rows)),
        "null_totals": sum(t is None for t in totals),
        "negative_totals": sum(1 for t in totals if t is not None and t < 0),
        "null_dates": sum(r.date is None for r in records),
        "month_first_warnings": sum("month-first" in m for m in handler.messages),
        "unparseable_date_warnings": sum(
            m.startswith("unparseable date") for m in handler.messages
        ),
        "threshold": round(threshold, 4),
        "high_value": len(high),
        "high_value_distinct_vendors": len({v for _, v, _ in high}),
        "threshold_excluding_negatives": round(threshold_no_neg, 4),
        "high_value_excluding_negatives": sum(
            1 for t in totals if t is not None and t >= threshold_no_neg
        ),
        "identical_receipt_groups": sorted(ids for ids in by_hash.values() if len(ids) > 1),
        "max_words_per_row": max(len(w) for w in words),
        "max_word_chars": max(len(x) for w in words for x in w),
        "max_ocr_chars_per_row": max(sum(len(x) for x in w) for w in words),
        "max_row_bytes": max(len(json.dumps(r)) for r in rows),
    }


def token_claims(db: Path, s: Settings) -> dict[str, Any]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(s.embed_model, revision=s.embed_revision)
    with closing(store.connect(db)) as conn:
        texts = [r.serialise() for r in store.high_value_records(conn)]
    n = sorted(len(tok(t)["input_ids"]) for t in texts)
    return {
        "tokenizer": f"{s.embed_model}@{s.embed_revision[:8]}",
        "high_value_receipts": len(n),
        "tokens_median": statistics.median(n),
        "tokens_p95": n[min(len(n) - 1, round(0.95 * (len(n) - 1)))],
        "tokens_max": n[-1],
        "over_512": sum(x > 512 for x in n),
        "over_1024": sum(x > 1024 for x in n),
    }


def main() -> None:
    s = Settings()
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--raw", type=Path, default=s.raw_jsonl)
    p.add_argument("--db", type=Path, default=s.db_path)
    p.add_argument(
        "--tokens", action="store_true", help="count tokens with the embedder's tokenizer"
    )
    args = p.parse_args()
    out = data_claims(args.raw, args.db, s.high_value_percentile)
    if args.tokens:
        out |= token_claims(args.db, s)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
