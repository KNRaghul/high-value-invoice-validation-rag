"""Command-line entry point: ``invoice-rag <command>``. A thin layer over ``pipeline``.

Results are printed as JSON on stdout; logs are JSON lines on stderr.
"""

import argparse
import json
from typing import Any

from invoice_rag import pipeline
from invoice_rag.config import Settings
from invoice_rag.logs import setup_logging


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="invoice-rag")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("load", help="parse the raw SROIE JSONL into SQLite and flag high-value records")
    sub.add_parser("index", help="embed + index new/changed high-value records (Qdrant + FTS5)")
    search = sub.add_parser("search", help="hybrid retrieval + rerank for one question")
    search.add_argument("question")
    ask = sub.add_parser("ask", help="answer a question with cited, grounding-checked receipts")
    ask.add_argument("question")
    args = parser.parse_args(argv)
    settings = Settings()
    setup_logging(settings.log_level)

    out: dict[str, Any]
    if args.cmd == "load":
        out = pipeline.load(settings)
    elif args.cmd == "index":
        out = pipeline.index_all(settings)
    else:
        with pipeline.session(settings) as c:
            if args.cmd == "search":
                out = pipeline.search(c, args.question)
            else:
                out = pipeline.ask(c, args.question)
    print(json.dumps(out, indent=1 if args.cmd in ("search", "ask") else None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
