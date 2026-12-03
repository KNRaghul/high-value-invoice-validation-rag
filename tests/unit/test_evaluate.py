"""Golden-set construction, metric maths, the stratified subset, checkpoints, and a full
evaluation run (with a simulated crash and resume) on a small synthetic dataset.

SQLite and embedded Qdrant are real (temp folder); the models are stand-ins. The real run on the
SROIE index is `scripts/eval.py`.
"""

import hashlib
import json
import math
import re
import sqlite3
from collections import Counter
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from invoice_rag import evaluate, golden, index, pipeline, store
from invoice_rag.config import Settings
from invoice_rag.golden import Question
from invoice_rag.llm import Message
from invoice_rag.records import Record

# --- Synthetic data: every template has at least one candidate -------------------------------


def raw(key: str, vendor: str, date: str, total: str, words: list[str]) -> dict[str, Any]:
    ent = {"company": vendor, "date": date, "address": "", "total": total}
    return {"key": key, "split": "train", "entities": ent, "words": [vendor, *words]}


ROWS = [
    raw("X1", "ALPHA MACHINERY", "01/02/2018", "120.00", ["SPRAYER 120.00"]),
    raw("X2", "BETA BOOKSTORE", "02/02/2018", "130.00", ["NOVEL 130.00"]),
    raw("X3", "OMEGA CAFE", "03/02/2018", "140.00", ["COFFEE 140.00"]),
    raw("X4", "GAMMA STATIONERY", "05/01/2018", "150.00", ["PAPER"]),
    raw("X5", "GAMMA STATIONERY", "05/01/2018", "160.00", ["INK"]),
    raw("X6", "GAMMA STATIONERY", "07/01/2018", "170.00", ["WRENCH"]),
    raw("X7", "GAMMA STATIONERY", "09/01/2018", "180.00", ["PEN"]),
    raw("X8", "GAMMA STATIONERY", "10/01/2018", "20.00", ["PEN"]),
    raw("L1", "DELTA KEDAI", "11/01/2018", "10.00", ["SWEETS"]),
    raw("M1", "MR. D.I.Y. (M) SDN BHD", "19/04/2018", "34.80", ["GLUE"]),
    raw("M2", "MR. D.I.Y. (M) SDN BHD", "19/04/2018", "34.80", ["GLUE"]),  # identical to M1
    raw("M3", "MR D.I.Y. (KUCHAI) SDN BHD", "01/03/2018", "200.00", ["DRILL"]),
]
HIGH = {"X1", "X2", "X3", "X4", "X5", "X6", "X7", "M3"}  # total >= 100
SIZES = {"A1": 5, "A2": 5, "A3": 5, "A4": 5, "A5": 5, "A6": 5, "U1": 5, "U2": 2, "U3": 2, "U4": 5}
VAGUE = [("Did I buy a sprayer?", golden._word("SPRAYER")), ("My most expensive receipt?", None)]


def load_rows(conn: sqlite3.Connection) -> None:
    store.upsert_records(conn, [Record.from_raw(r) for r in ROWS])
    conn.execute("UPDATE records SET is_high_value = (total >= 100)")
    conn.commit()


@pytest.fixture
def conn() -> Iterator[sqlite3.Connection]:
    c = store.connect(Path(":memory:"))
    load_rows(c)
    yield c
    c.close()


@pytest.fixture
def qs(conn: sqlite3.Connection) -> list[Question]:
    return golden.build(conn, seed=0, sizes=SIZES, vague=VAGUE)


def by_template(qs: list[Question], prefix: str) -> list[Question]:
    return [q for q in qs if q.qid.startswith(prefix)]


# --- Golden set ground truth, checked against plain SQL -----------------------------------------


def test_strata_and_ids(qs: list[Question]) -> None:
    assert len({q.qid for q in qs}) == len(qs)
    assert all(set(q.relevant) <= HIGH for q in qs)
    assert all((q.stratum == "unanswerable") == (not q.relevant) for q in qs)
    assert Counter(q.stratum for q in qs)["vague"] == 2


def test_vendor_total_uses_single_receipt_unambiguous_vendors(
    qs: list[Question], conn: sqlite3.Connection
) -> None:
    a1 = by_template(qs, "A1")
    assert sorted(q.relevant[0] for q in a1) == ["X1", "X2", "X3"]  # not M3: MR DIY is ambiguous
    for q in a1:
        (vendor, total) = conn.execute(
            "SELECT vendor, total FROM records WHERE id = ?", q.relevant
        ).fetchone()
        assert golden.display(vendor) in q.question and q.expected_totals == (total,)


def test_multi_receipt_group_has_every_receipt_and_total(qs: list[Question]) -> None:
    multi = [q for q in by_template(qs, "A2") if q.note.startswith("multi")]
    assert [(q.relevant, q.expected_totals) for q in multi] == [(("X4", "X5"), (150.0, 160.0))]
    assert "Gamma Stationery" in multi[0].question


def test_date_lookup_and_exact_amount_match_sql(
    qs: list[Question], conn: sqlite3.Connection
) -> None:
    for q in by_template(qs, "A3"):
        day = conn.execute("SELECT date FROM records WHERE id = ?", (q.relevant[0],)).fetchone()[0]
        on_day = [
            i for (i,) in conn.execute("SELECT id FROM records WHERE date = ? ORDER BY id", (day,))
        ]
        assert sorted(q.relevant) == on_day
    for q in by_template(qs, "A4"):
        (n,) = conn.execute(
            "SELECT COUNT(*) FROM records WHERE total = ?", q.expected_totals
        ).fetchone()
        assert n == 1


def test_item_and_vendor_amount_templates(qs: list[Question]) -> None:
    items = {q.question: q.relevant for q in by_template(qs, "A5")}
    assert any("wrench" in k and v == ("X6",) for k, v in items.items())
    a6 = by_template(qs, "A6")
    assert a6 and all(q.relevant and set(q.relevant) <= {"X4", "X5", "X6", "X7"} for q in a6)
    for q in a6:
        x = float(re.findall(r"over RM ([\d.]+)", q.question)[0])
        assert all(t > x for t in q.expected_totals)


def test_unanswerable_templates(qs: list[Question], conn: sqlite3.Connection) -> None:
    u1 = by_template(qs, "U1")
    assert [q.below_threshold for q in u1] == [("L1",)]
    u2 = by_template(qs, "U2")
    vendors = {golden.core(v) for (v,) in conn.execute("SELECT vendor FROM records")}
    assert u2 and all(
        golden.core(q.question.split(" at ")[1].rstrip("?")) not in vendors for q in u2
    )
    u4 = by_template(qs, "U4")
    dup = next(q for q in u4 if set(q.below_threshold) == {"M1", "M2"})
    assert dup.note == "2 below-threshold receipts, 1 distinct (content hash)"
    assert "19 April 2018" in dup.question or "2018-04-19" in dup.question


def test_vague_rules_and_errors(qs: list[Question], conn: sqlite3.Connection) -> None:
    v = by_template(qs, "V")
    assert [q.relevant for q in v] == [("X1",), ("M3",)]  # SPRAYER; highest total (200.00)
    with pytest.raises(ValueError, match="no relevant"):
        golden.build(conn, sizes=SIZES, vague=[("Any unicorns?", golden._word("UNICORN"))])


def test_build_is_deterministic(conn: sqlite3.Connection) -> None:
    a = golden.build(conn, seed=3, sizes=SIZES, vague=VAGUE)
    b = golden.build(conn, seed=3, sizes=SIZES, vague=VAGUE)
    assert a == b and evaluate.golden_digest(a) == evaluate.golden_digest(b)


def test_identical_receipts_share_a_class(conn: sqlite3.Connection) -> None:
    cls = golden.classes(conn)
    assert cls["M1"] == cls["M2"] and len(set(cls.values())) == len(ROWS) - 1


@pytest.mark.parametrize(
    ("vendor", "shown"),
    [
        ("MR. D.I.Y. (M) SDN BHD", "Mr. D.I.Y"),
        ("99 SPEED MART S/B", "99 Speed Mart"),
        ("AEON CO. (M) BHD.", "Aeon Co"),
        ("GARDENIA BAKERIES (KL) SDN BHD", "Gardenia Bakeries"),
    ],
)
def test_display_name(vendor: str, shown: str) -> None:
    assert golden.display(vendor) == shown


# --- Metric maths (hand-computed) ----------------------------------------------------------------


def test_retrieval_metrics_by_hand() -> None:
    m = evaluate.retrieval_metrics(["a", "b", "c"], ["c", "d"], {})
    assert (m["recall@1"], m["recall@3"], m["hit@3"], m["mrr"]) == (0.0, 0.5, 1.0, 1 / 3)
    assert m["ndcg@10"] == pytest.approx((1 / math.log2(4)) / (1 + 1 / math.log2(3)))


def test_identical_receipts_count_once() -> None:
    cls = {"a": "h1", "a2": "h1", "b": "h2"}
    m = evaluate.retrieval_metrics(["a", "a2", "b"], ["a2"], cls)  # a and a2 are the same receipt
    assert (m["recall@1"], m["mrr"], m["ndcg@10"]) == (1.0, 1.0, 1.0)
    assert evaluate.class_ranking(["a", "a2", "b"], cls) == ["h1", "h2"]


def q_(stratum: Any, relevant: tuple[str, ...], totals: tuple[float, ...] = ()) -> Question:
    return Question("Q", stratum, "T", "?", relevant, totals)


def r_(status: str, answer: str = "", citations: tuple[str, ...] = ()) -> dict[str, Any]:
    return {"status": status, "answer": answer, "citations": list(citations), "attempts": 1}


@pytest.mark.parametrize(
    ("q", "r", "correct"),
    [
        (
            q_("answerable", ("X4", "X5"), (150.0, 160.0)),
            r_("answered", "150.00 and 160.00", ("X4", "X5")),
            1.0,
        ),
        (
            q_("answerable", ("X4", "X5"), (150.0, 160.0)),
            r_("answered", "only 150.00", ("X4",)),
            0.0,
        ),
        (
            q_("answerable", ("X4",), (150.0,)),
            r_("answered", "MYR 150.00", ("X4", "X9")),
            0.0,
        ),  # extra cite
        (q_("answerable", ("X4",), (150.0,)), r_("not_found"), 0.0),
        (q_("unanswerable", ()), r_("not_found"), 1.0),
        (q_("unanswerable", ()), r_("could_not_verify"), 1.0),
        (q_("unanswerable", ()), r_("answered", "it was 5.00", ("X1",)), 0.0),
        (q_("unanswerable", ()), r_("llm_error"), 0.0),
        (q_("vague", ("X1", "X2")), r_("answered", "x", ("X2",)), 1.0),
        (q_("vague", ("X1", "X2")), r_("answered", "x", ("X3",)), 0.0),
    ],
)
def test_answer_metrics(q: Question, r: dict[str, Any], correct: float) -> None:
    assert evaluate.answer_metrics(q, r, {})["correct"] == correct


def test_answer_metrics_details() -> None:
    m = evaluate.answer_metrics(
        q_("answerable", ("X4", "X5"), (150.0, 160.0)),
        r_("answered", "RM 1,150.00, 150.00", ("X4", "X8")),
        {},
    )
    assert (m["totals_all"], m["totals_any"], m["citation_precision"], m["citation_recall"]) == (
        0.0,
        1.0,
        0.5,
        0.5,
    )
    assert evaluate.stated_amounts("MYR 1,007.50, 72.08 on 2018-03-12") >= {1007.5, 72.08}


# --- Stratified subset ---------------------------------------------------------------------


def test_subset_is_stratified_deterministic_and_sized(qs: list[Question]) -> None:
    templates = {q.template for q in qs}
    sub = evaluate.stratified_subset(qs, len(templates) + 3, seed=7)
    assert sub == evaluate.stratified_subset(qs, len(templates) + 3, seed=7)
    assert len(sub) == len(templates) + 3 == len(set(sub))
    picked = {q.template for q in qs if q.qid in sub}
    assert picked == templates  # every template, so every stratum, is represented
    with pytest.raises(ValueError, match="smaller than the number of templates"):
        evaluate.stratified_subset(qs, len(templates) - 1, seed=7)


# --- Checkpoints -------------------------------------------------------------------------------


def test_checkpoint_ignores_a_truncated_line_and_repairs_it(tmp_path: Path) -> None:
    p = tmp_path / "full.jsonl"
    evaluate.append_checkpoint(p, {"qid": "A"})
    with p.open("a") as f:
        f.write('{"qid": "B", "trunc')  # crash mid-write, no newline
    assert list(evaluate.read_checkpoint(p)) == ["A"]
    evaluate.end_last_line(p)
    evaluate.append_checkpoint(p, {"qid": "C"})
    assert list(evaluate.read_checkpoint(p)) == ["A", "C"]


# --- A whole run with stand-in models, a crash, and --resume -------------------------------------


class BagEmbedder:
    dim = 64

    def __init__(self) -> None:
        self.model_name, self.revision, self.max_seq_length = "test/bag", "rev-a", 1024

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for tok in re.findall(r"[a-z]+", text.lower()):
            v[hashlib.sha256(tok.encode()).digest()[0] % self.dim] += 1.0
        norm = sum(x * x for x in v) ** 0.5 or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class FakeLLM:
    """Cites the first shown receipt and states its total; fails on call `crash_at` if set."""

    def __init__(self, crash_at: int | None = None) -> None:
        self.calls = 0
        self.crash_at = crash_at

    def chat_json(self, model: str, messages: list[Message], schema: dict[str, Any]) -> str:
        self.calls += 1
        if self.crash_at is not None and self.calls >= self.crash_at:
            raise KeyboardInterrupt("simulated crash")
        if "queries" in schema.get("properties", {}):
            return json.dumps({"queries": ["receipt total"]})
        prompt = messages[-1]["content"]
        rid = re.search(r"\[receipt id=(\w+)\]", prompt)
        total = re.search(r"Total: MYR ([\d.]+)", prompt)
        assert rid and total
        return json.dumps(
            {"answer": f"The total was {total[1]}.", "citations": [rid[1]], "found": True}
        )

    def models(self) -> list[str]:
        return ["qwen3:4b", "qwen3:1.7b"]

    def close(self) -> None:
        pass


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    s = Settings(_env_file=None, db_path=tmp_path / "db.sqlite", qdrant_path=tmp_path / "q")
    with closing(store.connect(s.db_path)) as c:
        load_rows(c)
        index.sync(c, s.qdrant_path, BagEmbedder())
    return s


def builder(llm: FakeLLM) -> Any:
    return lambda s: pipeline.open_components(s, BagEmbedder(), None, llm)


def test_full_run_then_crash_and_resume(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(golden, "SIZES", SIZES)
    out = tmp_path / "run"
    n_sub = 14
    with pytest.raises(KeyboardInterrupt):
        evaluate.run(
            out, settings, subset=n_sub, build_components=builder(FakeLLM(crash_at=5)), vague=VAGUE
        )
    partial = {n: evaluate.read_checkpoint(out / f"{n}.jsonl") for n in evaluate.SYSTEMS}
    with pytest.raises(SystemExit, match="--resume"):
        evaluate.run(out, settings, subset=n_sub, build_components=builder(FakeLLM()), vague=VAGUE)
    evaluate.run(
        out, settings, subset=n_sub, resume=True, build_components=builder(FakeLLM()), vague=VAGUE
    )

    m = json.loads((out / "manifest.json").read_text())
    qs = evaluate.load_golden(out)
    ids = {q.qid for q in qs}
    amount = set(m["amount_qids"])
    assert amount and all(q.template.startswith(("A4", "A6")) for q in qs if q.qid in amount)
    for name in evaluate.SYSTEMS:
        lines = (out / f"{name}.jsonl").read_text().splitlines()
        rows = [json.loads(line) for line in lines]
        expected = amount if name == "no_amount_note" else ids  # the note ablation: answers only
        assert sorted(r["qid"] for r in rows) == sorted(expected), name  # complete, no duplicates
        for qid, row in partial[name].items():  # work done before the crash was kept, not redone
            assert next(r for r in rows if r["qid"] == qid) == row
        answered = {r["qid"] for r in rows if r["mode"] == "answer"}
        want = {"full": ids, "no_amount_note": amount}.get(name, set(m["subset"]))
        assert answered == want, name
    with pytest.raises(SystemExit, match="changed"):
        evaluate.run(
            out,
            settings,
            seed=1,
            resume=True,
            subset=n_sub,
            build_components=builder(FakeLLM()),
            vague=VAGUE,
        )

    summary = evaluate.write_report(out, settings, handcheck_n=6)
    assert set(summary["systems"]) == set(evaluate.SYSTEMS) - {"no_amount_note"}
    assert summary["amount_note"]["n"] == len(amount)  # paired: full vs no note, same questions
    full = summary["systems"]["full"]
    assert full["answers_all"]["all"]["n"] == len(qs)
    assert full["answers_subset"]["all"]["n"] == n_sub
    assert 0.0 <= full["retrieval"]["all"]["mrr"] <= 1.0
    report = (out / "report.md").read_text()
    for heading in (
        "## Retrieval",
        "## Answers: full system",
        "## Answers on the shared subset",
        "## Latency",
    ):
        assert heading in report
    hand = (out / "handcheck.md").read_text()
    assert hand.count("\n## ") == 6 and "**Reviewer:** (pending)" in hand
    (out / "handcheck_marks.json").write_text(
        json.dumps({qs[0].qid: {"mark": "agree", "note": "ok"}})
    )
    evaluate.write_report(out, settings, handcheck_n=len(qs))
    assert "**Reviewer:** agree — ok" in (out / "handcheck.md").read_text()


def test_unanswerable_with_filters_never_reaches_the_model(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(golden, "SIZES", SIZES)
    out = tmp_path / "run"
    evaluate.run(
        out, settings, subset=14, systems=["full"], build_components=builder(FakeLLM()), vague=VAGUE
    )
    rows = evaluate.read_checkpoint(out / "full.jsonl")
    u1 = next(q for q in evaluate.load_golden(out) if q.qid.startswith("U1"))
    assert rows[u1.qid]["status"] == "not_found" and rows[u1.qid]["ranking"] == []


# --- M7 review fixes -------------------------------------------------------------------------


def test_correct_depends_on_what_the_template_asks() -> None:
    how_much = Question("A1-1", "answerable", "A1 vendor total", "?", ("X4",), (150.0,))
    which = Question("A3-1", "answerable", "A3 date lookup", "?", ("X4", "X5"), (150.0, 160.0))
    # "how much": the totals must be stated; citing one of two receipts is fine if precise
    assert (
        evaluate.answer_metrics(how_much, r_("answered", "It was 150.00.", ("X4",)), {})["correct"]
        == 1.0
    )
    assert (
        evaluate.answer_metrics(how_much, r_("answered", "It was paid.", ("X4",)), {})["correct"]
        == 0.0
    )
    # "which receipts": every relevant receipt must be cited, totals not required
    assert (
        evaluate.answer_metrics(which, r_("answered", "These two.", ("X4", "X5")), {})["correct"]
        == 1.0
    )
    assert (
        evaluate.answer_metrics(which, r_("answered", "150.00 160.00", ("X4",)), {})["correct"]
        == 0.0
    )


def test_citation_metrics_only_for_answered_questions() -> None:
    m = evaluate.answer_metrics(q_("vague", ("X1",)), r_("not_found"), {})
    assert "citation_precision" not in m and "citation_recall" not in m


def test_failed_rows_are_retried_on_resume() -> None:
    ok = {"mode": "answer", "status": "answered", "queries": ["q", "p"]}
    assert evaluate.finished(ok, "full", True)
    assert not evaluate.finished(None, "full", True)
    assert not evaluate.finished({**ok, "status": "llm_error"}, "full", True)
    assert not evaluate.finished({**ok, "mode": "retrieval"}, "full", True)  # answer still owed
    assert evaluate.finished({"mode": "retrieval", "queries": ["q"]}, "with_reranker", False)
    assert not evaluate.finished({"mode": "retrieval", "queries": ["q"]}, "multi_query", False)


def test_resume_refuses_changed_settings(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(golden, "SIZES", SIZES)
    out = tmp_path / "run"
    evaluate.run(
        out,
        settings,
        subset=14,
        systems=["full"],
        limit=1,
        build_components=builder(FakeLLM()),
        vague=VAGUE,
    )
    changed = settings.model_copy(update={"rerank_top_n": 5})
    with pytest.raises(SystemExit, match="settings changed"):
        evaluate.run(
            out,
            changed,
            subset=14,
            resume=True,
            systems=["full"],
            build_components=builder(FakeLLM()),
            vague=VAGUE,
        )
    quieter = settings.model_copy(
        update={"log_level": "WARNING"}
    )  # log level is not a setting that matters
    evaluate.run(
        out,
        quieter,
        subset=14,
        resume=True,
        systems=["full"],
        limit=1,
        build_components=builder(FakeLLM()),
        vague=VAGUE,
    )


def test_known_rescans_share_a_class(
    conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(golden, "NEAR_DUPLICATES", {"X5": "X4"})
    cls = golden.classes(conn)
    assert cls["X5"] == cls["X4"] != cls["X6"]
    qs = golden.build(conn, seed=0, sizes=SIZES, vague=VAGUE)
    a2 = next(q for q in qs if set(q.relevant) == {"X4", "X5"})
    assert a2.note == "the same receipt scanned twice (one relevance class)"


def test_plan_orders_work_and_targets_the_note_ablation(qs: list[Question]) -> None:
    sub = [q.qid for q in qs[:3]]
    amount = [q.qid for q in qs if q.template.startswith("A4")]
    work = evaluate.plan(qs, sub, list(evaluate.SYSTEMS), amount)
    assert len(work) == len(set(work))
    note = [(qid, a) for n, qid, a in work if n == "no_amount_note"]
    assert note == [(qid, True) for qid in amount]  # answers only, on amount questions only
    first_answer = next(i for i, w in enumerate(work) if w[2])
    assert all(not a for _, _, a in work[:first_answer])  # retrieval-only passes come first
    assert work[first_answer][0] == "full"
