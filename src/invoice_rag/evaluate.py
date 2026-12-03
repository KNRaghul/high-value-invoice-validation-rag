"""Evaluation harness: golden questions -> retrieval and answer metrics, for the full system and
five ablations. ``scripts/eval.py`` is the command line.

- Every system runs the production code: ``Retriever`` (with the ``use_*`` switches) and
  ``answer_question``. Retrieval is captured at full depth (``rerank_candidates``) for the
  ranking metrics, while the answer model sees the usual top ``rerank_top_n``.
- Crash-safe: each finished question is appended to ``<out>/<system>.jsonl`` and fsync'd;
  ``--resume`` skips what is already there (a half-written last line is ignored).
- The answer subset (``--subset N``) is a fixed-seed sample stratified by template, chosen once
  and stored in the manifest, so every ablation answers exactly the same questions.
- Relevance is by class (content hash): identical receipts count once.
"""

import dataclasses
import hashlib
import json
import logging
import math
import os
import random
import re
import sqlite3
import statistics
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

from invoice_rag import pipeline, store
from invoice_rag.answer import answer_question
from invoice_rag.config import Settings
from invoice_rag.filters import VendorIndex, extract_filters
from invoice_rag.golden import Question, build, classes
from invoice_rag.multiquery import paraphrase
from invoice_rag.retrieve import Retrieval, Retriever

log = logging.getLogger(__name__)

# The full system is the default configuration (no reranker since M8). Each ablation changes one
# setting. "answer_on": "amount" answers every question whose filter has an amount condition
# (instead of the shared subset), for a paired test of the amount note in the prompt.
SYSTEMS: dict[str, dict[str, Any]] = {
    "full": {},
    "with_reranker": {"use_reranker": True},
    "dense_only": {"use_bm25": False},
    "bm25_only": {"use_dense": False},
    "no_filters": {"use_filters": False},
    "multi_query": {"multi_query": True},
    "no_amount_note": {"answer_amount_note": False, "answer_on": "amount"},
}
KS = (1, 3, 5, 10, 20)


# --- Metrics (pure) ----------------------------------------------------------------------------


def class_ranking(ranking: Sequence[str], cls: dict[str, str]) -> list[str]:
    """Record ids -> relevance classes, first occurrence kept (identical receipts count once)."""
    return list(dict.fromkeys(cls.get(i, i) for i in ranking))


def retrieval_metrics(
    ranking: Sequence[str], relevant: Iterable[str], cls: dict[str, str]
) -> dict[str, float]:
    rel = {cls.get(i, i) for i in relevant}
    ranked = class_ranking(ranking, cls)
    out: dict[str, float] = {}
    for k in KS:
        found = len(rel & set(ranked[:k]))
        out[f"recall@{k}"] = found / len(rel)
        out[f"hit@{k}"] = float(found > 0)
    first = next((i for i, c in enumerate(ranked) if c in rel), None)
    out["mrr"] = 0.0 if first is None else 1.0 / (first + 1)
    dcg = sum(1 / math.log2(i + 2) for i, c in enumerate(ranked[:10]) if c in rel)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(rel), 10)))
    out["ndcg@10"] = dcg / idcg
    return out


_AMOUNT = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")


def stated_amounts(text: str) -> set[float]:
    return {round(float(m.replace(",", "")), 2) for m in _AMOUNT.findall(text)}


TOTALS_TEMPLATES = ("A1", "A2")  # "how much / what was the total" questions


def answer_metrics(q: Question, r: dict[str, Any], cls: dict[str, str]) -> dict[str, float]:
    """Per-question answer outcome. 'correct' means:
    - A1/A2 (how much?): answered, every expected total stated, every citation relevant;
    - A3-A6 (which receipt?): answered and citing exactly the relevant receipts (by class);
    - unanswerable: refused (not_found or could_not_verify);
    - vague: answered, with every citation relevant.
    Citation precision and recall are only defined (and averaged) for answered questions."""
    status = r["status"]
    answered = status == "answered"
    rel = {cls.get(i, i) for i in q.relevant}
    cited = {cls.get(i, i) for i in r["citations"]}
    precision = len(cited & rel) / len(cited) if cited else 0.0
    out = {
        "answered": float(answered),
        "could_not_verify": float(status == "could_not_verify"),
        "llm_error": float(status == "llm_error"),
        "attempts": float(r["attempts"]),
    }
    if q.stratum == "unanswerable":
        out["correct"] = float(status in ("not_found", "could_not_verify"))
        out["refused"] = out["correct"]
        return out
    if answered:
        out["citation_precision"] = precision
        out["citation_recall"] = len(cited & rel) / len(rel)
    if q.stratum == "vague":
        out["correct"] = float(answered and cited <= rel and bool(cited))
        return out
    stated = stated_amounts(r["answer"]) if answered else set()
    want = {round(t, 2) for t in q.expected_totals}
    out["totals_all"] = float(answered and want <= stated)
    out["totals_any"] = float(answered and bool(want & stated))
    if q.template.startswith(TOTALS_TEMPLATES):
        out["correct"] = float(answered and want <= stated and bool(cited) and cited <= rel)
    else:
        out["correct"] = float(answered and bool(cited) and cited == rel)
    return out


def mean(xs: Iterable[float]) -> float:
    xs = list(xs)
    return round(statistics.fmean(xs), 4) if xs else float("nan")


def stratified_subset(qs: Sequence[Question], n: int, seed: int) -> list[str]:
    """n question ids, proportional to template sizes (largest remainder, >= 1 per template),
    sampled with a fixed seed. Deterministic for the same questions, n and seed."""
    by_t: dict[str, list[str]] = defaultdict(list)
    for q in qs:
        by_t[q.template].append(q.qid)
    n = min(n, len(qs))
    templates = sorted(by_t)
    if n < len(templates):
        raise ValueError(f"--subset {n} is smaller than the number of templates ({len(templates)})")
    quota = {t: max(1, math.floor(n * len(by_t[t]) / len(qs))) for t in templates}
    rest = sorted(
        templates,
        key=lambda t: (-(n * len(by_t[t]) / len(qs) - math.floor(n * len(by_t[t]) / len(qs))), t),
    )
    i = 0
    while sum(quota.values()) < n:
        t = rest[i % len(rest)]
        if quota[t] < len(by_t[t]):
            quota[t] += 1
        i += 1
    while sum(quota.values()) > n:  # the >= 1 floor can overshoot: trim the largest quotas
        t = max(templates, key=lambda t: (quota[t], t))
        quota[t] -= 1
    rnd = random.Random(seed)
    return sorted(qid for t in templates for qid in rnd.sample(sorted(by_t[t]), quota[t]))


# --- Checkpoints -----------------------------------------------------------------------------


def read_checkpoint(path: Path) -> dict[str, dict[str, Any]]:
    """qid -> result. A truncated last line (a crash mid-write) is ignored."""
    done: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        done[row["qid"]] = row
    return done


def end_last_line(path: Path) -> None:
    """After a crash mid-write, terminate the partial last line so the next row starts clean."""
    if path.exists() and path.stat().st_size and not path.read_bytes().endswith(b"\n"):
        with path.open("ab") as f:
            f.write(b"\n")


def append_checkpoint(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=True) + "\n")  # ASCII: no raw U+2028 line breaks
        f.flush()
        os.fsync(f.fileno())


# --- Running a system ------------------------------------------------------------------------


class Capture:
    """Wraps a full-depth Retriever: keeps the whole ranking, hands answer_question the top n."""

    def __init__(self, inner: Retriever, top_n: int) -> None:
        self.inner, self.top_n = inner, top_n
        self.last: Retrieval | None = None

    def retrieve(self, question: str, extra_queries: Sequence[str] = ()) -> Retrieval:
        res = self.inner.retrieve(question, extra_queries)
        self.last = res
        return dataclasses.replace(res, hits=res.hits[: self.top_n])


def system_settings(base: Settings, name: str) -> Settings:
    return base.model_copy(update={k: v for k, v in SYSTEMS[name].items() if k != "answer_on"})


def run_question(
    c: pipeline.Components, s: Settings, name: str, q: Question, answer: bool
) -> dict[str, Any]:
    deep = s.model_copy(update={"rerank_top_n": s.rerank_candidates})
    reranker = c.reranker if s.use_reranker else None
    capture = Capture(Retriever(deep, c.conn, c.client, c.embedder, reranker), s.rerank_top_n)  # type: ignore[arg-type]
    t0 = time.perf_counter()
    row: dict[str, Any] = {
        "qid": q.qid,
        "system": name,
        "mode": "answer" if answer else "retrieval",
    }
    if answer:
        r = answer_question(q.question, capture, c.llm, s)
        row.update(
            status=r.status,
            answer=r.answer,
            citations=r.citations,
            found=r.found,
            attempts=r.attempts,
            problems=r.problems,
            queries=r.queries,
            draft=r.draft,
            timings_ms={**r.retrieval.timings_ms, **r.timings_ms},
        )
    else:
        extra = paraphrase(q.question, c.llm, s.rewrite_model, s.n_queries) if s.multi_query else []
        capture.retrieve(q.question, extra)
        assert capture.last is not None
        row.update(queries=[q.question, *extra], timings_ms=capture.last.timings_ms)
    assert capture.last is not None
    row["ranking"] = [h.record.id for h in capture.last.hits]
    row["allowed"] = capture.last.allowed
    row["seconds"] = round(time.perf_counter() - t0, 3)
    return row


# --- Orchestration ---------------------------------------------------------------------------


def finished(row: dict[str, Any] | None, system: str, answer: bool) -> bool:
    """A checkpoint row counts as done unless the LLM failed (llm_error) or, for multi-query, the
    paraphrase call failed (only the original query was searched): those are retried on resume.
    An answer-mode item is not satisfied by a retrieval-only row."""
    if row is None or (answer and row["mode"] != "answer"):
        return False
    if row.get("status") == "llm_error":
        return False
    return not (SYSTEMS[system].get("multi_query") and len(row.get("queries", [])) < 2)


def golden_digest(qs: Sequence[Question]) -> str:
    blob = "\n".join(json.dumps(q.to_json(), sort_keys=True) for q in qs)
    return hashlib.sha256(blob.encode()).hexdigest()


def prepare(
    out: Path, s: Settings, seed: int, subset: int, resume: bool, vague: Sequence[Any] | None = None
) -> tuple[list[Question], list[str], list[str]]:
    with closing(store.connect(s.db_path)) as conn:
        qs = build(conn, seed=seed, vague=vague)
        amount_qids = amount_filtered(conn, qs)
    digest = golden_digest(qs)
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        m = json.loads(manifest_path.read_text())
        if not resume:
            raise SystemExit(f"{out} already holds a run: pass --resume, or choose another --out")
        now = {k: v for k, v in json.loads(s.model_dump_json()).items() if k != "log_level"}
        then = {k: v for k, v in m["settings"].items() if k != "log_level"}
        if (
            m["golden_sha256"] != digest
            or m["seed"] != seed
            or m["subset_n"] != subset
            or now != then
        ):
            raise SystemExit(
                "--resume refused: the golden set, seed, subset size or settings changed"
            )
        return qs, m["subset"], m.get("amount_qids", [])
    out.mkdir(parents=True, exist_ok=True)
    sub = stratified_subset(qs, subset, seed)
    with (out / "golden.jsonl").open("w", encoding="utf-8") as f:
        for q in qs:
            f.write(json.dumps(q.to_json(), ensure_ascii=False) + "\n")
    manifest = {
        "seed": seed,
        "subset_n": subset,
        "subset": sub,
        "amount_qids": amount_qids,
        "golden_sha256": digest,
        "questions": len(qs),
        "systems": list(SYSTEMS),
        "settings": json.loads(s.model_dump_json()),
    }
    manifest_path.write_text(json.dumps(manifest, indent=1))
    return qs, sub, amount_qids


def plan(
    qs: Sequence[Question],
    subset: Sequence[str],
    systems: Sequence[str],
    amount_qids: Sequence[str] = (),
) -> list[tuple[str, str, bool]]:
    """(system, qid, answer?) in run order: retrieval-only passes first (fast), then answers for
    the full system on every question, then each ablation's answers on the shared subset, then
    the amount-note ablation on the amount-filtered questions (answers only: its retrieval is
    the full system's)."""
    sub, amount = set(subset), set(amount_qids)
    usual = [n for n in systems if n != "full" and not SYSTEMS[n].get("answer_on")]
    special = [n for n in systems if SYSTEMS[n].get("answer_on") == "amount"]
    work = [(name, q.qid, False) for name in usual for q in qs if q.qid not in sub]
    work += [("full", q.qid, True) for q in qs] if "full" in systems else []
    work += [(name, q.qid, True) for name in usual for q in qs if q.qid in sub]
    work += [(name, q.qid, True) for name in special for q in qs if q.qid in amount]
    return work


def amount_filtered(conn: sqlite3.Connection, qs: Sequence[Question]) -> list[str]:
    """Questions whose deterministic filter has an amount condition (the amount note applies)."""
    vi = VendorIndex(v for (v,) in conn.execute("SELECT DISTINCT vendor FROM records"))
    return [q.qid for q in qs if extract_filters(q.question, vi).amount]


def run(
    out: Path,
    s: Settings,
    *,
    seed: int = 0,
    subset: int = 30,
    resume: bool = False,
    systems: Sequence[str] = tuple(SYSTEMS),
    limit: int | None = None,
    build_components: Callable[[Settings], pipeline.Components] = pipeline.build_components,
    vague: Sequence[Any] | None = None,
) -> None:
    qs, sub, amount_qids = prepare(out, s, seed, subset, resume, vague)
    by_id = {q.qid: q for q in qs}
    work = plan(qs, sub, systems, amount_qids)
    for name in systems:
        end_last_line(out / f"{name}.jsonl")
    done = {name: read_checkpoint(out / f"{name}.jsonl") for name in systems}
    todo = [(n, qid, a) for n, qid, a in work if not finished(done[n].get(qid), n, a)]
    already = len(work) - len(todo)
    if limit is not None:
        todo = todo[:limit]
    log.info(
        "eval plan",
        extra={"total": len(work), "already_done": already, "todo": len(todo)},
    )
    if not todo:
        return
    needs_reranker = any(system_settings(s, n).use_reranker for n in systems)
    c = build_components(s.model_copy(update={"use_reranker": needs_reranker}))
    try:
        t_start = time.perf_counter()
        for k, (name, qid, answer) in enumerate(todo, 1):
            row = run_question(c, system_settings(s, name), name, by_id[qid], answer)
            append_checkpoint(out / f"{name}.jsonl", row)
            elapsed = time.perf_counter() - t_start
            log.info(
                "eval progress",
                extra={
                    "n": k,
                    "of": len(todo),
                    "system": name,
                    "qid": qid,
                    "mode": row["mode"],
                    "status": row.get("status"),
                    "seconds": row["seconds"],
                    "elapsed_s": round(elapsed),
                    "eta_s": round(elapsed / k * (len(todo) - k)),
                },
            )
    finally:
        pipeline.close_components(c)


# --- Report ------------------------------------------------------------------------------------


def load_golden(out: Path) -> list[Question]:
    qs = []
    for line in (out / "golden.jsonl").read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        for k in ("relevant", "expected_totals", "below_threshold"):
            d[k] = tuple(d[k])
        qs.append(Question(**d))
    return qs


def summarise(out: Path, cls: dict[str, str]) -> dict[str, Any]:
    qs = load_golden(out)
    m = json.loads((out / "manifest.json").read_text())
    sub = set(m["subset"])
    res: dict[str, Any] = {"questions": len(qs), "subset": sorted(sub), "systems": {}}
    ceiling: dict[str, list[dict[str, float]]] = defaultdict(list)  # a perfect ranking's scores
    for q in qs:
        if q.relevant:
            perfect = retrieval_metrics(list(q.relevant), q.relevant, cls)
            ceiling[q.stratum].append(perfect)
            ceiling["all"].append(perfect)
    res["retrieval_ceiling"] = {
        k: {"n": len(v), **{mk: mean(x[mk] for x in v) for mk in v[0]}} for k, v in ceiling.items()
    }
    for name in m["systems"]:
        rows = read_checkpoint(out / f"{name}.jsonl")
        if not rows or SYSTEMS.get(name, {}).get("answer_on"):
            continue
        sys_out: dict[str, Any] = {"done": len(rows)}
        # retrieval: every question with relevant receipts
        ret: dict[str, list[dict[str, float]]] = defaultdict(list)
        empty_unans = []
        for q in qs:
            r = rows.get(q.qid)
            if r is None:
                continue
            if q.relevant:
                ret[q.stratum].append(retrieval_metrics(r["ranking"], q.relevant, cls))
                ret["all"].append(ret[q.stratum][-1])
            else:
                empty_unans.append(float(not r["ranking"]))
        sys_out["retrieval"] = {
            k: {"n": len(v), **{mk: mean(x[mk] for x in v) for mk in v[0]}}
            for k, v in ret.items()
            if v
        }
        sys_out["unanswerable_empty_retrieval"] = {"n": len(empty_unans), "rate": mean(empty_unans)}
        # answers, overall and on the shared subset
        for scope, only in (("all", None), ("subset", sub)):
            per: dict[str, list[dict[str, float]]] = defaultdict(list)
            for q in qs:
                r = rows.get(q.qid)
                if r is None or r["mode"] != "answer" or (only is not None and q.qid not in only):
                    continue
                a = answer_metrics(q, r, cls)
                per[q.stratum].append(a)
                per["all"].append(a)
            if per:
                sys_out[f"answers_{scope}"] = {
                    k: {
                        "n": len(v),
                        **{
                            mk: mean(x.get(mk, float("nan")) for x in v if mk in x)
                            for mk in sorted({mk for x in v for mk in x})
                        },
                    }
                    for k, v in per.items()
                }
        sys_out["latency_s_subset"] = _dist(
            [r["seconds"] for qid, r in rows.items() if r["mode"] == "answer" and qid in sub]
        )
        secs = [r["seconds"] for r in rows.values() if r["mode"] == "answer"]
        rsecs = [r["seconds"] for r in rows.values() if r["mode"] == "retrieval"]
        sys_out["latency_s"] = {
            "answer": _dist(secs),
            "retrieval_only": _dist(rsecs),
            "stage_ms_mean": {
                st: mean(r["timings_ms"][st] for r in rows.values() if st in r["timings_ms"])
                for st in sorted({st for r in rows.values() for st in r["timings_ms"]})
            },
        }
        res["systems"][name] = sys_out
    res["amount_note"] = _amount_note_pairs(out, qs, cls, m.get("amount_qids", []))
    return res


def _amount_note_pairs(
    out: Path, qs: Sequence[Question], cls: dict[str, str], amount_qids: Sequence[str]
) -> dict[str, Any]:
    """Paired comparison on the amount-filtered questions: full system (note in the prompt) vs
    the same system without the note. Only questions both answered are compared."""
    full = read_checkpoint(out / "full.jsonl")
    bare = read_checkpoint(out / "no_amount_note.jsonl")
    by_id = {q.qid: q for q in qs}
    pairs = []
    for qid in amount_qids:
        a, b = full.get(qid), bare.get(qid)
        if a and b and a["mode"] == b["mode"] == "answer":
            pairs.append(
                (
                    qid,
                    answer_metrics(by_id[qid], a, cls)["correct"],
                    answer_metrics(by_id[qid], b, cls)["correct"],
                )
            )
    return {
        "n": len(pairs),
        "correct_with_note": mean(p[1] for p in pairs),
        "correct_without_note": mean(p[2] for p in pairs),
        "only_with_note": [p[0] for p in pairs if p[1] > p[2]],
        "only_without_note": [p[0] for p in pairs if p[2] > p[1]],
    }


def _dist(xs: list[float]) -> dict[str, float]:
    if not xs:
        return {"n": 0}
    xs = sorted(xs)
    return {
        "n": len(xs),
        "mean": round(statistics.fmean(xs), 1),
        "p50": round(xs[len(xs) // 2], 1),
        "p95": round(xs[min(len(xs) - 1, math.ceil(0.95 * len(xs)) - 1)], 1),
        "max": round(xs[-1], 1),
    }


# --- Written outputs: results.json, report.md, handcheck.md -------------------------------------

LABELS = {
    "full": "full system",
    "with_reranker": "with reranker",
    "no_amount_note": "no amount note",
    "dense_only": "dense only (no BM25)",
    "bm25_only": "BM25 only (no dense)",
    "no_filters": "no metadata filters",
    "multi_query": "multi-query on",
}


def _f(x: Any, pct: bool = True) -> str:
    if not isinstance(x, float) or math.isnan(x):
        return "-"
    return f"{100 * x:.1f}" if pct else f"{x:.3f}"


def _ms(x: Any) -> str:
    return "-" if not isinstance(x, float) or math.isnan(x) else f"{x:,.0f}"


def write_report(out: Path, s: Settings, handcheck_n: int = 20) -> dict[str, Any]:
    seed = json.loads((out / "manifest.json").read_text())["seed"]  # the run's own seed
    with closing(store.connect(s.db_path)) as conn:
        cls = classes(conn)
        summary = summarise(out, cls)
        (out / "results.json").write_text(json.dumps(summary, indent=1))
        qs = load_golden(out)
        (out / "report.md").write_text(_report_md(summary, qs, out), encoding="utf-8")
        (out / "handcheck.md").write_text(
            _handcheck_md(out, qs, conn, cls, handcheck_n, seed), encoding="utf-8"
        )
    return summary


def _report_md(summary: dict[str, Any], qs: Sequence[Question], out: Path) -> str:
    syss = summary["systems"]
    counts: dict[str, int] = defaultdict(int)
    for q in qs:
        counts[q.template] += 1
    lines = [
        "# Evaluation report",
        "",
        f"{summary['questions']} golden questions; answer subset of {len(summary['subset'])} "
        "(fixed seed, stratified by template), shared by every ablation.",
        "",
        "| Template | Questions |",
        "|---|---|",
        *[f"| {t} | {n} |" for t, n in sorted(counts.items())],
        "",
        "## Retrieval (questions with relevant receipts; class-based, top 20 candidates)",
        "",
        "| System | n | recall@1 | recall@3 | recall@5 | recall@20 | hit@3 | MRR | nDCG@10 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    rows_all = [(LABELS[n], r["retrieval"].get("all")) for n, r in syss.items()]
    rows_all.append(("*ceiling: a perfect ranking*", summary["retrieval_ceiling"].get("all")))
    for label, a in rows_all:
        if a:
            lines.append(
                f"| {label} | {a['n']} | {_f(a['recall@1'])} | {_f(a['recall@3'])} | "
                f"{_f(a['recall@5'])} | {_f(a['recall@20'])} | {_f(a['hit@3'])} | "
                f"{_f(a['mrr'], False)} | {_f(a['ndcg@10'], False)} |"
            )
    lines += [
        "",
        "Recall@k divides by the number of relevant receipts, so questions with more than k "
        "relevant receipts (most vague ones) cannot reach 100 %; the ceiling row shows the best "
        "possible score.",
    ]
    for stratum in ("answerable", "vague"):
        lines += [
            "",
            f"Retrieval, {stratum} only:",
            "",
            "| System | n | recall@3 | hit@3 | MRR |",
            "|---|---|---|---|---|",
        ]
        stratum_rows = [(LABELS[n], r["retrieval"].get(stratum)) for n, r in syss.items()]
        stratum_rows.append(("*ceiling*", summary["retrieval_ceiling"].get(stratum)))
        for label, a in stratum_rows:
            if a:
                lines.append(
                    f"| {label} | {a['n']} | {_f(a['recall@3'])} | {_f(a['hit@3'])} "
                    f"| {_f(a['mrr'], False)} |"
                )
    lines += [
        "",
        "Unanswerable questions whose filters left nothing to retrieve (so the model "
        "is never called):",
        "",
        "| System | n | empty retrieval |",
        "|---|---|---|",
    ]
    for name, r in syss.items():
        u = r["unanswerable_empty_retrieval"]
        lines.append(f"| {LABELS[name]} | {u['n']} | {_f(u['rate'])} |")
    full = syss.get("full", {}).get("answers_all")
    if full:
        lines += [
            "",
            "## Answers: full system, every question",
            "",
            "| Stratum | n | correct | answered | all totals stated | citation precision "
            "(answered) | could not verify | LLM error |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for k in ("answerable", "unanswerable", "vague", "all"):
            a = full.get(k)
            if a:
                lines.append(
                    f"| {k} | {a['n']} | {_f(a['correct'])} | {_f(a['answered'])} | "
                    f"{_f(a.get('totals_all', float('nan')))} | "
                    f"{_f(a.get('citation_precision', float('nan')))} | "
                    f"{_f(a['could_not_verify'])} | {_f(a['llm_error'])} |"
                )
    lines += [
        "",
        "## Answers on the shared subset: full system vs ablations",
        "",
        "| System | n | correct (all) | answerable | unanswerable | vague | could not verify "
        "| LLM error | mean answer time (s), same questions |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in syss.items():
        a = r.get("answers_subset")
        if a:
            cell = {
                k: _f(a.get(k, {}).get("correct"))
                for k in ("all", "answerable", "unanswerable", "vague")
            }
            cnv = _f(a.get("all", {}).get("could_not_verify"))
            err = _f(a.get("all", {}).get("llm_error"))
            lines.append(
                f"| {LABELS[name]} | {a.get('all', {}).get('n', 0)} | {cell['all']} | "
                f"{cell['answerable']} | {cell['unanswerable']} | {cell['vague']} | {cnv} | "
                f"{err} | {r['latency_s_subset'].get('mean', '-')} |"
            )
    note = summary.get("amount_note", {})
    if note.get("n"):
        lines += [
            "",
            "## Amount note in the prompt (paired, amount-filtered questions)",
            "",
            "| Questions | correct with the note | correct without | only right with "
            "| only right without |",
            "|---|---|---|---|---|",
            f"| {note['n']} | {_f(note['correct_with_note'])} | "
            f"{_f(note['correct_without_note'])} | {', '.join(note['only_with_note']) or '-'} | "
            f"{', '.join(note['only_without_note']) or '-'} |",
        ]
    lines += [
        "",
        "## Latency (seconds per question)",
        "",
        "| System | answer mean | answer p95 | retrieval-only mean | rerank ms (mean) "
        "| llm ms (mean) |",
        "|---|---|---|---|---|---|",
    ]
    for name, r in syss.items():
        lat = r["latency_s"]
        lines.append(
            f"| {LABELS[name]} | {lat['answer'].get('mean', '-')} | "
            f"{lat['answer'].get('p95', '-')} | {lat['retrieval_only'].get('mean', '-')} | "
            f"{_ms(lat['stage_ms_mean'].get('rerank'))} | {_ms(lat['stage_ms_mean'].get('llm'))} |"
        )
    lines += [
        "",
        "## Vague questions: rank of the first relevant receipt (1 = top; - = not in top 20)",
        "",
        "| Question | " + " | ".join(LABELS[n] for n in syss) + " |",
        "|---|" + "---|" * len(syss),
    ]
    cls_rows = {n: read_checkpoint(out / f"{n}.jsonl") for n in syss}
    for q in qs:
        if q.stratum != "vague":
            continue
        ranks = []
        for n in syss:
            r = cls_rows[n].get(q.qid)
            ids = r["ranking"] if r else []
            ranks.append(next((str(i + 1) for i, x in enumerate(ids) if x in q.relevant), "-"))
        lines.append(
            f"| {q.qid} {q.question} ({len(q.relevant)} relevant) | " + " | ".join(ranks) + " |"
        )
    return "\n".join(lines) + "\n"


def _handcheck_md(
    out: Path, qs: Sequence[Question], conn: Any, cls: dict[str, str], n: int, seed: int
) -> str:
    rows = read_checkpoint(out / "full.jsonl")
    answered = [q for q in qs if (r := rows.get(q.qid)) is not None and r["mode"] == "answer"]
    if not answered:
        return "# Hand check\n\nNo full-system answers yet.\n"
    quota = {"answerable": round(n * 0.6), "unanswerable": round(n * 0.2)}
    quota["vague"] = n - sum(quota.values())
    rnd = random.Random(seed)
    picked: list[Question] = []
    for stratum, k in quota.items():
        pool = sorted((q for q in answered if q.stratum == stratum), key=lambda q: q.qid)
        by_t: dict[str, list[Question]] = defaultdict(list)
        for q in pool:
            by_t[q.template].append(q)
        order = [q for t in sorted(by_t) for q in rnd.sample(by_t[t], len(by_t[t]))]
        take = [
            order_t[i]
            for i in range(max(map(len, by_t.values()), default=0))
            for order_t in [[q for q in order if q.template == t] for t in sorted(by_t)]
            if i < len(order_t)
        ]  # round-robin across templates
        picked += take[:k]
    marks_path = out / "handcheck_marks.json"
    marks = json.loads(marks_path.read_text()) if marks_path.exists() else {}
    got: dict[str, int] = defaultdict(int)
    for q in picked:
        got[q.stratum] += 1
    lines = [
        f"# Hand check ({len(picked)} items, full system)",
        "",
        f"Selected with the run's seed ({seed}), round-robin across templates: "
        + ", ".join(f"{got[k]} {k}" for k in ("answerable", "unanswerable", "vague"))
        + ". 'Auto' is the harness's own scoring; 'Reviewer' is the manual mark from reading "
        "the cited receipts.",
        "",
    ]
    for i, q in enumerate(picked, 1):
        r = rows[q.qid]
        a = answer_metrics(q, r, cls)
        mk = marks.get(q.qid, {})
        lines += [f"## {i}. {q.qid} ({q.template})", "", f"**Question:** {q.question}", ""]
        if q.relevant:
            truth = store.get_records(conn, list(q.relevant))
            lines.append(
                "**Ground truth:** "
                + "; ".join(
                    f"{t.id} {t.vendor}, {t.date}, MYR {t.total:.2f}"
                    if t.total is not None
                    else t.id
                    for t in truth
                )
            )
        else:
            lines.append(
                "**Ground truth:** none indexed (should be refused)"
                + (
                    f"; below-threshold receipts: {', '.join(q.below_threshold)}"
                    if q.below_threshold
                    else ""
                )
            )
        lines += [
            "",
            f"**Status:** {r['status']} (attempts {r['attempts']})",
            "",
            f"**Answer:** {r['answer']}",
            "",
            f"**Citations:** {', '.join(r['citations']) or '-'}",
            "",
            f"**Auto:** correct={int(a['correct'])}"
            + (f", all totals stated={int(a['totals_all'])}" if "totals_all" in a else "")
            + (
                f", citation precision={a['citation_precision']:.2f}"
                if "citation_precision" in a
                else ""
            ),
            "",
            f"**Reviewer:** {mk.get('mark', '(pending)')}"
            + (f" — {mk['note']}" if mk.get("note") else ""),
            "",
        ]
        for rec in store.get_records(conn, list(r["citations"])):
            lines += [
                f"<details><summary>Cited {rec.id}</summary>",
                "",
                "```text",
                rec.serialise(),
                "```",
                "",
                "</details>",
                "",
            ]
    return "\n".join(lines) + "\n"
