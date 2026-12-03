"""Property-based tests: invariants of grounding, filters, threshold, hashing and parsing.

Each test states a rule over many generated inputs and checks it against an oracle that, where
practical, does not reuse the code under test (a comparison table, stdlib ``statistics``,
``datetime``). Two reuse it by definition: P1's number pool is ``numbers()`` of the cited
receipts' serialised text, and P3 compares ``mark_high_value``'s threshold with
``compute_threshold``, which the quantiles test checks independently.
The ``@example`` cases pin the boundary inputs that a plausible one-token slip in the code
would get wrong, so those slips are caught on every run, not only on lucky draws.
"""

import operator
import random
import statistics
from collections.abc import Callable, Iterable, Sequence
from contextlib import closing
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from string import ascii_uppercase
from typing import Any

import pytest
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st

from invoice_rag import store
from invoice_rag.answer import Answer, check_grounding, numbers, split_dates
from invoice_rag.filters import VendorIndex, allowed_ids, extract_filters
from invoice_rag.parsing import clean_ocr, parse_date, parse_total
from invoice_rag.records import Record
from invoice_rag.retrieve import Hit

# English names, hard-coded on purpose: calendar.month_name follows the locale.
MONTHS = [
    *("January", "February", "March", "April", "May", "June"),
    *("July", "August", "September", "October", "November", "December"),
]
MON = [m[:3] for m in MONTHS]
NO_VENDORS = VendorIndex([])

DateForm = Callable[[date], str]


def raw(
    key: str, total: str, raw_date: str = "01/01/2018", words: Sequence[str] = ()
) -> dict[str, Any]:
    ent = {"company": f"SHOP {key}", "date": raw_date, "address": "", "total": total}
    return {"key": key, "split": "test", "entities": ent, "words": list(words)}


def rec(key: str, raw_date: str, total: str, words: Sequence[str]) -> Record:
    return Record.from_raw(raw(key, total, raw_date, words))


def ordinal(n: int) -> str:
    suffix = "th" if 11 <= n % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def last_day(year: int, month: int) -> int:
    return (date(year + month // 12, month % 12 + 1, 1) - timedelta(days=1)).day


def iso_or_none(year: int, month: int, day: int) -> str | None:
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


dates_2000s = st.dates(min_value=date(2000, 1, 1), max_value=date(2099, 12, 31))


# --- P1: grounding accepts exactly the numbers of the CITED receipts -----------------------

RECS = [
    rec("X100", "14/03/2018", "1,007.50", ["PAINT 5L 80.00", "QTY 3"]),
    rec("X200", "15/01/2018", "220.00", ["A4 PAPER 45.00"]),
    rec("X300", "02/02/2017", "77.70", ["TEA 6.60", "RICE 12.30"]),
]
SHOWN = [Hit(r, 0.0) for r in RECS]


def pool(records: Iterable[Record]) -> set[float]:
    return {round(v, 2) for r in records for v in numbers(r.serialise())}


CANDIDATES = sorted(pool(RECS) | {0.0, 1.0, 2.0, 3.0, 4.0, 9.99})


@settings(max_examples=200)
@given(
    cites=st.lists(st.sampled_from([r.id for r in RECS]), min_size=1, max_size=6),
    pick=st.none() | st.sampled_from(CANDIDATES),  # None: say the raw citation count
)
@example(cites=["X100"], pick=220.0)  # X200's total: shown to the model but not cited
@example(cites=["X100", "X100"], pick=None)  # "2" receipts, but only one distinct is cited
def test_grounding_accepts_exactly_the_cited_receipts_numbers(
    cites: list[str], pick: float | None
) -> None:
    x = float(len(cites)) if pick is None else pick
    cited = [r for r in RECS if r.id in cites]
    ans = Answer(answer=f"It shows {x:.2f}.", citations=cites, found=True)
    accepted = round(x, 2) in pool(cited) or x == len(cited)
    assert (check_grounding(ans, SHOWN) == []) == accepted


# --- P2: each comparator phrase selects exactly the totals its operator implies ------------

COMPARE: dict[str, Callable[[float, float], bool]] = {
    **dict.fromkeys(["over", "above", "more than", "greater than", "exceeding"], operator.gt),
    "at least": operator.ge,
    **dict.fromkeys(["under", "below", "less than", "cheaper than"], operator.lt),
    "at most": operator.le,
}
cents = st.integers(100, 500_000).map(lambda c: Decimal(c).scaleb(-2))


@pytest.mark.parametrize("phrase", sorted(COMPARE))
@settings(deadline=None, max_examples=40)
@given(
    totals=st.lists(cents, min_size=1, max_size=8),
    pick=st.integers(0, 7),
    offset=st.sampled_from([Decimal("-0.01"), Decimal(0), Decimal("0.01")]),
    prefix=st.sampled_from(["", "RM ", "RM", "MYR "]),
)
@example(totals=[Decimal("10.00"), Decimal("20.00")], pick=0, offset=Decimal(0), prefix="RM ")
def test_amount_phrase_selects_exactly_the_matching_totals(
    phrase: str, totals: list[Decimal], pick: int, offset: Decimal, prefix: str
) -> None:
    x = totals[pick % len(totals)] + offset  # on, just under or just over a stored total
    with closing(store.connect(Path(":memory:"))) as conn:
        store.upsert_records(
            conn, [Record.from_raw(raw(f"R{i}", str(t))) for i, t in enumerate(totals)]
        )
        conn.execute("UPDATE records SET is_high_value = 1")
        got = allowed_ids(conn, extract_filters(f"receipts {phrase} {prefix}{x}", NO_VENDORS))
    assert got == [f"R{i}" for i, t in enumerate(totals) if COMPARE[phrase](float(t), float(x))]


# --- P3: threshold is the inclusive percentile of the non-null totals ----------------------

totals_st = st.lists(
    st.none() | st.integers(-1000, 1_000_000).map(lambda c: c / 100), min_size=1, max_size=30
).filter(lambda ts: any(t is not None for t in ts))


@given(totals_st, st.integers(1, 99), st.randoms())
@example([0.0, 10.0], 50, random.Random(0))  # 0.00 is a real amount, not a missing one
@example([None, 0.0, 0.0, 4.0], 50, random.Random(0))
def test_threshold_is_the_inclusive_percentile_of_the_non_null_totals(
    ts: list[float | None], p: int, rnd: random.Random
) -> None:
    vals = [t for t in ts if t is not None]
    expected = statistics.quantiles(vals, n=100, method="inclusive")[p - 1]
    got = store.compute_threshold(ts, p)
    assert got == pytest.approx(expected, abs=1e-9)
    assert min(vals) <= got <= max(vals)
    shuffled = list(ts)
    rnd.shuffle(shuffled)
    assert store.compute_threshold(shuffled, p) == got
    assert got <= store.compute_threshold(ts, min(p + 1, 99))


@settings(deadline=None, max_examples=50)
@given(totals_st, st.floats(0.5, 99.5))
@example([None, 0.0, 10.0], 50.0)
@example([None, 0.0, 0.0], 50.0)  # threshold equals the totals; 0.00 receipts are flagged
def test_mark_high_value_flags_exactly_totals_at_or_above_the_threshold(
    ts: list[float | None], p: float
) -> None:
    with closing(store.connect(Path(":memory:"))) as conn:
        store.upsert_records(
            conn,
            [
                Record.from_raw(raw(f"R{i:02}", "" if t is None else f"{t:.2f}"))
                for i, t in enumerate(ts)
            ],
        )
        thr = store.mark_high_value(conn, p)
        flagged = [r.id for r in store.high_value_records(conn)]
    assert thr == store.compute_threshold(ts, p)
    assert flagged == [f"R{i:02}" for i, t in enumerate(ts) if t is not None and t >= thr]
    assert flagged  # the largest total is always high-value


# --- P4: content hash follows the whole serialised text; totals render and round-trip ------

ocr_lines = st.lists(st.text(alphabet="AB 1.\t", max_size=8), max_size=4)


@given(st.none() | st.integers(-100_000, 10_000_000).map(lambda c: c / 100), ocr_lines, ocr_lines)
@example(0.0, ["A"], ["B"])  # OCR-only change; and a 0.00 total is not "unknown"
def test_hash_follows_the_serialised_text_and_total_round_trips(
    total: float | None, a: list[str], b: list[str]
) -> None:
    base = Record(
        id="X1",
        vendor="SHOP",
        date="2018-01-01",
        raw_date="01/01/2018",
        address=None,
        total=total,
        raw_total="",
        ocr_text=clean_ocr(a),
        source_file="X1.jpg",
        split="train",
    )
    other = base.model_copy(update={"ocr_text": clean_ocr(b)})
    assert (base.content_hash() == other.content_hash()) == (base.serialise() == other.serialise())
    shown = base.serialise().split("\n", 1)[0].split("Total: ", 1)[1].split(" | ", 1)[0]
    if total is None:
        assert shown == "unknown"
    else:
        assert shown.startswith("MYR ")
        assert parse_total(shown.removeprefix("MYR ")) == round(total, 2)


# --- P5: grounding reads every date form that the filters read ------------------------------

ANSWER_DATE_FORMS: dict[str, DateForm] = {
    "iso": lambda d: d.isoformat(),
    "dd/mm/yyyy": lambda d: f"{d.day:02}/{d.month:02}/{d.year}",
    "d Month yyyy": lambda d: f"{d.day} {MONTHS[d.month - 1]} {d.year}",
    "dth of Month yyyy": lambda d: f"{ordinal(d.day)} of {MONTHS[d.month - 1]} {d.year}",
    "dth Mon, yyyy": lambda d: f"{ordinal(d.day)} {MON[d.month - 1]}, {d.year}",
    "Month d, yyyy": lambda d: f"{MONTHS[d.month - 1]} {d.day}, {d.year}",
    "Month dth, yyyy": lambda d: f"{MONTHS[d.month - 1]} {ordinal(d.day)}, {d.year}",
    "Mon dth yyyy": lambda d: f"{MON[d.month - 1]} {ordinal(d.day)} {d.year}",
}


@pytest.mark.parametrize("form", list(ANSWER_DATE_FORMS))
@settings(max_examples=40)
@given(d=dates_2000s, other=dates_2000s)
def test_grounding_reads_every_date_form_the_filters_read(form: str, d: date, other: date) -> None:
    text = ANSWER_DATE_FORMS[form](d)
    f = extract_filters(f"receipts on {text}", NO_VENDORS)
    assert (f.date_from, f.date_to) == (d.isoformat(), d.isoformat())
    found, rest = split_dates(f"Paid on {text}.")
    assert found == [d.isoformat()]
    assert numbers(rest) == []
    ans = Answer(answer=f"Paid on {text}.", citations=["X1"], found=True)
    same_day = rec("X1", d.strftime("%d/%m/%Y"), "10.00", ["ITEM 10.00"])
    assert check_grounding(ans, [Hit(same_day, 0.0)]) == []
    assume(other != d)
    other_day = rec("X1", other.strftime("%d/%m/%Y"), "10.00", ["ITEM 10.00"])
    problems = check_grounding(ans, [Hit(other_day, 0.0)])
    assert problems == [f"date {d.isoformat()} is not the date of a cited receipt"]


# --- P6: parse_date round-trips every supported shape ---------------------------------------

FULL_YEAR_FORMS: dict[str, DateForm] = {
    "dd/mm/yyyy": lambda d: f"{d.day:02}/{d.month:02}/{d.year}",
    "d-m-yyyy": lambda d: f"{d.day}-{d.month}-{d.year}",
    "dd.mm.yyyy": lambda d: f"{d.day:02}.{d.month:02}.{d.year}",
    "yyyy-mm-dd": lambda d: f"{d.year}-{d.month:02}-{d.day:02}",
    "yyyy/m/d": lambda d: f"{d.year}/{d.month}/{d.day}",
    "yyyy.m.d": lambda d: f"{d.year}.{d.month}.{d.day}",
    "yyyy-m-d": lambda d: f"{d.year}-{d.month}-{d.day}",
    "d Mon yyyy": lambda d: f"{d.day} {MON[d.month - 1]} {d.year}",
    "dd-MON-yyyy": lambda d: f"{d.day:02}-{MON[d.month - 1].upper()}-{d.year}",
    "d/Month/yyyy": lambda d: f"{d.day}/{MONTHS[d.month - 1]}/{d.year}",
    "Mon d, yyyy": lambda d: f"{MON[d.month - 1]} {d.day}, {d.year}",
    "Month d yyyy": lambda d: f"{MONTHS[d.month - 1]} {d.day} {d.year}",
    "yyyymmdd": lambda d: f"{d.year}{d.month:02}{d.day:02}",
    "ddmmyyyy": lambda d: f"{d.day:02}{d.month:02}{d.year}",
    "(dd/mm/yyyy)": lambda d: f" ({d.day:02}/{d.month:02}/{d.year}) ",
}
TWO_DIGIT_YEAR_FORMS: dict[str, DateForm] = {
    "dd/mm/yy": lambda d: f"{d.day:02}/{d.month:02}/{d.year % 100:02}",
    "d-m-yy": lambda d: f"{d.day}-{d.month}-{d.year % 100:02}",
    "dd.mm.yy": lambda d: f"{d.day:02}.{d.month:02}.{d.year % 100:02}",
    "d MON yy": lambda d: f"{d.day} {MON[d.month - 1].upper()} {d.year % 100:02}",
}


@pytest.mark.parametrize("form", list(FULL_YEAR_FORMS))
@given(st.dates(min_value=date(1900, 1, 1), max_value=date(2099, 12, 31)))
@example(date(1987, 6, 5))  # a 19xx yyyymmdd, single-digit day and month
@example(date(2018, 3, 5))
def test_parse_date_round_trips_every_full_year_shape(form: str, d: date) -> None:
    s = FULL_YEAR_FORMS[form](d)
    assert parse_date(s) == d.isoformat(), s


@pytest.mark.parametrize("form", list(TWO_DIGIT_YEAR_FORMS))
@given(dates_2000s)
def test_parse_date_reads_two_digit_years_as_20yy(form: str, d: date) -> None:
    s = TWO_DIGIT_YEAR_FORMS[form](d)
    assert parse_date(s) == d.isoformat(), s


@given(st.integers(1, 31), st.integers(1, 31), st.integers(1900, 2099), st.sampled_from("/-."))
def test_numeric_dates_are_day_first_then_month_first(a: int, b: int, y: int, sep: str) -> None:
    assert parse_date(f"{a}{sep}{b}{sep}{y}") == (iso_or_none(y, b, a) or iso_or_none(y, a, b))


# --- P7: parse_total round-trips any 2-decimal amount ---------------------------------------

TOTAL_FORMS = ["{}", "{:,}", "RM {:,}", "RM{}", "RM{:,}", "rm {:,}", "$ {:,}", "${}", " RM {:,} "]


@pytest.mark.parametrize("fmt", TOTAL_FORMS)
@given(st.integers(-(10**10), 10**10).map(lambda c: Decimal(c).scaleb(-2)))
@example(Decimal("1234567.89"))  # two thousands separators
@example(Decimal("-100000000.00"))
def test_parse_total_round_trips(fmt: str, x: Decimal) -> None:
    assert parse_total(fmt.format(x)) == float(x)


# --- P8: several dates in any order and format give the span of all of them -----------------

SPAN_FORMS: dict[str, DateForm] = {
    "iso": lambda d: d.isoformat(),
    "d/m/yyyy": lambda d: f"{d.day}/{d.month}/{d.year}",
    "dd.mm.yy": lambda d: f"{d.day:02}.{d.month:02}.{d.year % 100:02}",
    "d Month yyyy": lambda d: f"{d.day} {MONTHS[d.month - 1]} {d.year}",
}


@given(
    ds=st.lists(dates_2000s, min_size=1, max_size=4),
    forms=st.lists(st.sampled_from(sorted(SPAN_FORMS)), min_size=4, max_size=4),
)
@example(ds=[date(2018, 3, 9), date(2018, 3, 5)], forms=["iso"] * 4)  # descending
@example(ds=[date(2018, 3, 1), date(2018, 3, 31), date(2018, 3, 9)], forms=["iso"] * 4)
def test_several_dates_give_the_span_in_any_order(ds: list[date], forms: list[str]) -> None:
    q = "receipts on " + " and ".join(SPAN_FORMS[fm](d) for d, fm in zip(ds, forms, strict=False))
    f = extract_filters(q, NO_VENDORS)
    assert (f.date_from, f.date_to) == (min(ds).isoformat(), max(ds).isoformat())
    assert f.amount == ()


# --- P9: vendor names match whole words only -----------------------------------------------


@given(
    key=st.text(alphabet=ascii_uppercase, min_size=3, max_size=4),
    pre=st.text(alphabet=ascii_uppercase, max_size=3),
    suf=st.text(alphabet=ascii_uppercase, max_size=3),
)
@example(key="AEON", pre="X", suf="Y")
@example(key="ONE", pre="PH", suf="")
def test_vendor_names_match_whole_words_only(key: str, pre: str, suf: str) -> None:
    vi = VendorIndex([key])
    assume(vi.by_key)  # generic words ("THE", "SHOP") are never indexed
    assert vi.match(f"receipts at {key.lower()} please") == (key,)
    assume(pre or suf)
    assert vi.match(f"receipts at {pre}{key}{suf} please") == ()


# --- P10: every documented month spelling is read ------------------------------------------


def month_names(mo: int) -> list[str]:
    full = MONTHS[mo - 1]
    names = [full, full[:3], full.lower(), full[:3].upper(), *(["Sept"] if mo == 9 else [])]
    return list(dict.fromkeys(names))


MONTH_SPELLINGS = [(mo, name) for mo in range(1, 13) for name in month_names(mo)]


@pytest.mark.parametrize(("mo", "name"), MONTH_SPELLINGS)
@settings(max_examples=25)
@given(y=st.integers(1900, 2099), data=st.data())
def test_every_month_name_is_read(mo: int, name: str, y: int, data: st.DataObject) -> None:
    last = last_day(y, mo)
    f = extract_filters(f"spending in {name} {y}", NO_VENDORS)
    assert (f.date_from, f.date_to) == (f"{y:04}-{mo:02}-01", f"{y:04}-{mo:02}-{last:02}")
    d = data.draw(st.integers(1, last), label="day")
    iso = date(y, mo, d).isoformat()
    for q in (f"on {d} {name} {y}", f"on {name} {d}, {y}"):
        f = extract_filters(q, NO_VENDORS)
        assert (f.date_from, f.date_to) == (iso, iso), q
