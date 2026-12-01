import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from invoice_rag import store
from invoice_rag.filters import (
    Filters,
    VendorIndex,
    allowed_ids,
    extract_filters,
    normalise_vendor,
)
from invoice_rag.records import Record

VENDORS = [
    "MR D.I.Y. (M) SDN BHD",
    "MR. D. I. Y. (KUCHAI) SDN BHD",
    "MR.D.I.Y(M)SDN BHD",
    "AEON CO. (M) BHD.",
    "AEON CO. (M) SDN BHD",
    "SANYU STATIONERY SHOP",
    "99 SPEED MART S/B",
    "WAHIN HARDWARE SDN BHD",
    "THE STORE (MALAYSIA) SDN BHD",
    "F&P PHARMACY",
    "DOMINO'S PIZZA",
    "GARDENIA BAKERIES (KL) SDN BHD",
]
VI = VendorIndex(VENDORS)
MR_DIY = ("MR D.I.Y. (M) SDN BHD", "MR. D. I. Y. (KUCHAI) SDN BHD", "MR.D.I.Y(M)SDN BHD")
AEON = ("AEON CO. (M) BHD.", "AEON CO. (M) SDN BHD")


# --- Vendor normalisation and matching ----------------------------------------------------


@pytest.mark.parametrize(
    ("name", "key"),
    [
        ("MR D.I.Y. (M) SDN BHD", "MR DIY"),
        ("MR. D. I. Y. (KUCHAI) SDN BHD", "MR DIY"),
        ("MR.D.I.Y(M)SDN BHD", "MR DIY"),
        ("AEON CO. (M) BHD.", "AEON"),
        ("99 SPEED MART S/B", "99 SPEED MART"),
        ("GARDENIA BAKERIES (KI ) SDN BHD", "GARDENIA BAKERIES"),
        ("GARDENIA BAKERIES (KI SDN BHD", "GARDENIA BAKERIES"),  # unclosed bracket
        ("F&P PHARMACY", "FP PHARMACY"),
        ("DOMINO'S PIZZA", "DOMINOS PIZZA"),
        ("S.H.H. MOTOR (SUNGAI RENGIT) SDN. BHD.", "SHH MOTOR"),
        ("SDN BHD", "SDN"),  # never strips to nothing
        ("what did I pay at mr diy?", "WHAT DID I PAY AT MR DIY"),
    ],
)
def test_normalise_vendor(name: str, key: str) -> None:
    assert normalise_vendor(name) == key


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("How much did I spend at MR DIY?", MR_DIY),
        ("total at Mr. D.I.Y. last time", MR_DIY),
        ("mr.d.i.y receipts", MR_DIY),
        ("AEON receipts", AEON),
        ("aeon co bill", AEON),
        ("what did I buy at sanyu stationery shop", ("SANYU STATIONERY SHOP",)),
        ("what did I buy at sanyu stationary shop", ("SANYU STATIONERY SHOP",)),  # typo, fuzzy
        ("How much at 99 speedmart", ("99 SPEED MART S/B",)),  # spaces ignored
        ("F&P Pharmacy total", ("F&P PHARMACY",)),
        ("dominos pizza order", ("DOMINO'S PIZZA",)),
        ("aeon and mr diy", tuple(sorted(AEON + MR_DIY))),  # several vendors OR'ed
    ],
)
def test_vendor_match(question: str, expected: tuple[str, ...]) -> None:
    assert VI.match(question) == tuple(sorted(expected))


@pytest.mark.parametrize(
    "question",
    [
        "Which hardware store bills were above RM 200?",  # not WAHIN HARDWARE (per-word rule)
        "what did I spend at the store",  # THE STORE is all generic words
        "Gardenia bread",  # partial names do not match
        "show me the most expensive receipt",
        "what is the total amount on the receipt",
        "",
    ],
)
def test_vendor_no_match(question: str) -> None:
    assert VI.match(question) == ()


def test_short_keys_need_exact_match() -> None:
    vi = VendorIndex(["AEON CO. (M) BHD", "AB"])  # "AB" is below the 3-char minimum
    assert vi.match("AEN receipts") == ()  # 4-char key: no fuzzy
    assert vi.match("AB receipts") == ()
    assert "AB" not in {k for k in vi.by_key}


# --- Dates -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "date_from", "date_to"),
    [
        ("receipts on 2018-03-12", "2018-03-12", "2018-03-12"),
        ("receipts on 12/03/2018", "2018-03-12", "2018-03-12"),  # day-first
        ("receipts on 12.03.18", "2018-03-12", "2018-03-12"),
        ("receipts on 12 March 2018", "2018-03-12", "2018-03-12"),
        ("receipts on 12th of march 2018", "2018-03-12", "2018-03-12"),
        ("receipts on March 12, 2018", "2018-03-12", "2018-03-12"),
        ("receipts on mar 1st 2018", "2018-03-01", "2018-03-01"),
        ("spending in March 2018", "2018-03-01", "2018-03-31"),
        ("spending in feb 2016", "2016-02-01", "2016-02-29"),  # leap year
        ("spending in 2017", "2017-01-01", "2017-12-31"),
        ("from 2018-01-05 to 2018-01-09", "2018-01-05", "2018-01-09"),
        ("no date here", None, None),
        ("on 31/31/2018", None, None),  # impossible: no filter
    ],
)
def test_dates(question: str, date_from: str | None, date_to: str | None) -> None:
    f = extract_filters(question, VI)
    assert (f.date_from, f.date_to) == (date_from, date_to)


# --- Amounts -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "amount"),
    [
        ("bills over RM 100", ((">", 100.0),)),
        ("bills above 99.50", ((">", 99.5),)),
        ("more than MYR1,200.50", ((">", 1200.5),)),
        ("at least RM 80", ((">=", 80.0),)),
        ("under RM 300", (("<", 300.0),)),
        ("less than 300", (("<", 300.0),)),
        ("at most RM 75.25", (("<=", 75.25),)),
        ("between 50 and 100", ((">=", 50.0), ("<=", 100.0))),
        ("between RM 100 and RM 50", ((">=", 50.0), ("<=", 100.0))),  # order-insensitive
        ("total of RM 63.60", ((">=", 63.595), ("<=", 63.605))),
        ("total of 63.60", ((">=", 63.595), ("<=", 63.605))),
        ("over 100 but under 200", ((">", 100.0), ("<", 200.0))),
        ("receipts on 12.03.2018", ()),  # a date is not an amount
        ("receipts on 2018-03-12 over RM 50", ((">", 50.0),)),
        ("top 5 receipts", ()),  # a bare integer is not an amount
    ],
)
def test_amounts(question: str, amount: tuple[tuple[str, float], ...]) -> None:
    assert extract_filters(question, VI).amount == amount


def test_combined_filters() -> None:
    f = extract_filters("MR DIY receipts in March 2018 over RM 100", VI)
    assert f == Filters(
        vendors=MR_DIY, date_from="2018-03-01", date_to="2018-03-31", amount=((">", 100.0),)
    )
    assert not f.is_empty
    assert Filters().is_empty


@given(st.text())
def test_extract_never_raises(question: str) -> None:
    f = extract_filters(question, VI)
    assert all(op in (">", ">=", "<", "<=") for op, _ in f.amount)


@given(st.decimals(min_value=0, max_value=99999, places=2))
def test_over_amount_roundtrip(x: object) -> None:
    assert extract_filters(f"spent over RM {x}", VI).amount == ((">", float(str(x))),)


# --- allowed_ids against SQLite ----------------------------------------------------------


def raw(key: str, vendor: str, date: str, total: str) -> dict[str, Any]:
    entities = {"company": vendor, "date": date, "address": "", "total": total}
    return {"key": key, "split": "train", "entities": entities, "words": [vendor]}


@pytest.fixture
def conn() -> Iterator[sqlite3.Connection]:
    c = store.connect(Path(":memory:"))
    rows = [
        raw("A1", "MR D.I.Y. (M) SDN BHD", "12/03/2018", "150.00"),
        raw("A2", "MR. D. I. Y. (KUCHAI) SDN BHD", "20/03/2018", "300.00"),
        raw("A3", "AEON CO. (M) BHD.", "12/03/2018", "500.00"),
        raw("A4", "SANYU STATIONERY SHOP", "", "400.00"),  # null date
        raw("A5", "WAHIN HARDWARE SDN BHD", "01/01/2017", ""),  # null total, not high-value
        raw("L1", "99 SPEED MART S/B", "12/03/2018", "5.00"),  # low value
        raw("L2", "99 SPEED MART S/B", "12/03/2018", "6.00"),
        raw("L3", "99 SPEED MART S/B", "12/03/2018", "7.00"),
        raw("L4", "AEON CO. (M) BHD.", "12/03/2018", "8.00"),
        raw("L5", "MR D.I.Y. (M) SDN BHD", "12/03/2018", "9.00"),
        raw("L6", "MR D.I.Y. (M) SDN BHD", "12/03/2018", "10.00"),
        raw("L7", "MR D.I.Y. (M) SDN BHD", "12/03/2018", "11.00"),
    ]
    store.upsert_records(c, [Record.from_raw(r) for r in rows])
    store.mark_high_value(c, 70)  # 11 totals -> pos 7 -> 150.00: A1..A4 are high-value
    yield c
    c.close()


def ids(conn: sqlite3.Connection, question: str) -> list[str] | None:
    vi = VendorIndex(v for (v,) in conn.execute("SELECT DISTINCT vendor FROM records"))
    return allowed_ids(conn, extract_filters(question, vi))


def test_allowed_ids(conn: sqlite3.Connection) -> None:
    assert ids(conn, "most expensive receipt") is None  # no filter
    assert ids(conn, "MR DIY receipts") == ["A1", "A2"]  # variants OR'ed, low-value L5..L7 out
    assert ids(conn, "receipts on 12/03/2018") == ["A1", "A3"]  # low-value L* never returned
    assert ids(conn, "MR DIY in March 2018 over RM 200") == ["A2"]
    assert ids(conn, "bills between 300 and 500") == ["A2", "A3", "A4"]  # inclusive
    assert ids(conn, "bills over 300") == ["A3", "A4"]  # strict
    assert ids(conn, "total of RM 150.00") == ["A1"]
    assert ids(conn, "receipts in 2018") == ["A1", "A2", "A3"]  # null date excluded


def test_below_threshold_vendor_gives_empty_list(conn: sqlite3.Connection) -> None:
    assert ids(conn, "99 speed mart receipts") == []  # vendor known, but only low-value
    assert ids(conn, "WAHIN HARDWARE bill") == []  # null total is never high-value
    assert ids(conn, "receipts in 2016") == []


def test_allowed_ids_rejects_bad_operator(conn: sqlite3.Connection) -> None:
    with pytest.raises(ValueError, match="operator"):
        allowed_ids(conn, Filters(amount=(("; DROP TABLE records; --", 1.0),)))
