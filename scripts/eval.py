"""Run the evaluation: golden set -> full system + 5 ablations -> results.json, report.md,
handcheck.md in --out. One command; resumable after a crash with --resume.

    uv run python scripts/eval.py --out data/eval/run1                # everything (many hours)
    uv run python scripts/eval.py --out data/eval/run1 --resume       # continue after a crash
    uv run python scripts/eval.py --out data/eval/run1 --report-only  # rewrite the reports
    uv run python scripts/eval.py --out data/eval/smoke --limit 5     # first 5 work items only

Order of work: retrieval-only passes for the ablations (fast), then full-system answers on
every question, then each ablation's answers on the shared --subset.
"""

import argparse
from pathlib import Path

from invoice_rag.config import Settings
from invoice_rag.evaluate import SYSTEMS, run, write_report
from invoice_rag.logs import setup_logging


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--out", type=Path, required=True, help="run folder (checkpoints and reports)")
    p.add_argument("--seed", type=int, default=0, help="golden-set and subset seed (default 0)")
    p.add_argument("--subset", type=int, default=30, help="questions answered by each ablation")
    p.add_argument("--resume", action="store_true", help="continue a run in --out")
    p.add_argument(
        "--systems",
        default=",".join(SYSTEMS),
        help="comma-separated subset of: " + ", ".join(SYSTEMS),
    )
    p.add_argument("--limit", type=int, default=None, help="stop after this many work items")
    p.add_argument("--report-only", action="store_true", help="only (re)write the reports")
    args = p.parse_args(argv)
    systems = [x for x in args.systems.split(",") if x]
    unknown = set(systems) - set(SYSTEMS)
    if unknown:
        p.error(f"unknown systems: {sorted(unknown)}")
    s = Settings()
    setup_logging(s.log_level)
    if not args.report_only:
        run(
            args.out,
            s,
            seed=args.seed,
            subset=args.subset,
            resume=args.resume,
            systems=systems,
            limit=args.limit,
        )
    write_report(args.out, s)
    names = ", ".join(str(args.out / n) for n in ("report.md", "handcheck.md", "results.json"))
    print(f"reports: {names}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
