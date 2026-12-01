"""Command-line entry point: ``invoice-rag <command>``."""

import argparse
import json
import logging
from contextlib import closing
from dataclasses import asdict

from invoice_rag import store
from invoice_rag.config import Settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="invoice-rag")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("load", help="parse the raw SROIE JSONL into SQLite and flag high-value records")
    sub.add_parser("index", help="embed + index new/changed high-value records (Qdrant + FTS5)")
    search = sub.add_parser("search", help="hybrid retrieval + rerank for one question")
    search.add_argument("question")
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
    elif args.cmd == "index":
        from invoice_rag.embed import Embedder  # heavy import (torch), only when needed
        from invoice_rag.index import sync

        embedder = Embedder.from_settings(settings)
        with closing(store.connect(settings.db_path)) as conn:
            report = sync(conn, settings.qdrant_path, embedder)
        print(
            json.dumps(
                {
                    **asdict(report),
                    "embed_model": embedder.model_name,
                    "embed_revision": embedder.revision,
                }
            )
        )
    elif args.cmd == "search":
        from invoice_rag.embed import Embedder
        from invoice_rag.index import open_qdrant
        from invoice_rag.retrieve import Reranker, Retriever

        embedder, reranker = Embedder.from_settings(settings), Reranker.from_settings(settings)
        with (
            closing(store.connect(settings.db_path)) as conn,
            closing(open_qdrant(settings.qdrant_path)) as client,
        ):
            res = Retriever(settings, conn, client, embedder, reranker).retrieve(args.question)
        print(
            json.dumps(
                {
                    "filters": asdict(res.filters),
                    "allowed": res.allowed,
                    "candidates": res.candidates,
                    "hits": [
                        {
                            "record_id": h.record.id,
                            "vendor": h.record.vendor,
                            "date": h.record.date,
                            "total": h.record.total,
                            "rrf": round(h.rrf_score, 5),
                            "rerank": None if h.rerank_score is None else round(h.rerank_score, 4),
                        }
                        for h in res.hits
                    ],
                    "timings_ms": res.timings_ms,
                },
                indent=1,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
