"""Command-line entry point: ``invoice-rag <command>``."""

import argparse
import json
import logging
from contextlib import closing

from invoice_rag import store
from invoice_rag.config import Settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="invoice-rag")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("load", help="parse the raw SROIE JSONL into SQLite and flag high-value records")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = Settings()

    if args.cmd == "load":
        records = store.load_jsonl(settings.raw_jsonl, settings.currency)
        with closing(store.connect(settings.db_path)) as conn:
            n = store.upsert_records(conn, records)
            store.set_meta(conn, "dataset_revision", settings.dataset_revision)
            threshold = store.mark_high_value(conn, settings.high_value_percentile)
            (high,) = conn.execute(
                "SELECT COUNT(*) FROM records WHERE is_high_value = 1"
            ).fetchone()
            (null_total,) = conn.execute(
                "SELECT COUNT(*) FROM records WHERE total IS NULL"
            ).fetchone()
            (null_date,) = conn.execute(
                "SELECT COUNT(*) FROM records WHERE date IS NULL"
            ).fetchone()
        print(
            json.dumps(
                {
                    "records": n,
                    "high_value": high,
                    "percentile": settings.high_value_percentile,
                    "threshold": round(threshold, 4),
                    "null_total": null_total,
                    "null_date": null_date,
                    "db": str(settings.db_path),
                }
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
