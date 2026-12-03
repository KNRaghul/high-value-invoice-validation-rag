"""Deterministic metadata filters extracted from the question: vendor, date range, amount.

No model is involved. Vendors are matched against the vendor names of *all* stored records
(not only high-value ones), so a question about a below-threshold vendor yields a filter that
matches no indexed record, and retrieval returns nothing instead of a look-alike receipt.

Vendor matching: both the question and every vendor name go through ``normalise_vendor``
(upper case, parenthesised branch tags and trailing legal suffixes removed, spaced initials
joined: ``MR. D.I.Y. (M) SDN BHD`` -> ``MR DIY``). A vendor matches when its normalised name
appears as whole words in the question, or equals a run of question words with spaces removed
(``99 SPEEDMART``), or is fuzzily equal to a same-length run of question words: ``difflib`` ratio
>= 0.85 overall and >= 0.8 for every word pair (names of 5+ characters only; the per-word rule
stops ``WHICH HARDWARE`` matching ``WAHIN HARDWARE``). Names made only of generic words
(``THE STORE``) are never matched, since ordinary questions contain them. Every vendor whose
name matches is kept and the variants are OR'ed together. A partial name (``GARDENIA`` for
``GARDENIA BAKERIES``) does not match; such questions get no vendor filter.

Dates are read day-first like the receipts. A full date gives a one-day range, ``March 2018`` a
month, ``in 2018`` a year; several dates give the range spanning all of them. Amounts:
``over/above/more than/greater than/exceeding X`` (>), ``at least X`` (>=),
``under/below/less than/cheaper than X`` (<), ``at most X`` (<=), ``between X and Y``
(inclusive), and an exact ``RM 63.60`` / ``63.60`` (+/- 0.005). Spans read as dates are never
read as amounts.
"""

import calendar
import difflib
import re
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass

from invoice_rag.parsing import _MONTHS, parse_date_quiet

FUZZY_RATIO = 0.85
FUZZY_WORD_RATIO = 0.8
FUZZY_MIN_CHARS = 5
_LEGAL_SUFFIXES = {"SDN", "BHD", "SB", "CO", "BERHAD"}
_GENERIC_WORDS = {
    *("THE", "AND", "STORE", "SHOP", "MART", "CAFE", "FOOD", "COFFEE", "BOOK", "HOUSE", "CITY"),
    *("RESTAURANT", "RESTORAN", "HARDWARE", "PHARMACY", "STATIONERY", "TRADING", "ENTERPRISE"),
    *("MARKETING", "SERVICE"),
}

_MONTH = (
    r"(?:JAN(?:UARY)?|FEB(?:RUARY)?|MAR(?:CH)?|APR(?:IL)?|MAY|JUNE?|JULY?|AUG(?:UST)?"
    r"|SEP(?:T(?:EMBER)?)?|OCT(?:OBER)?|NOV(?:EMBER)?|DEC(?:EMBER)?)"
)
_FULL_DATES = [
    re.compile(r"\b\d{4}[-/.]\d{1,2}[-/.]\d{1,2}\b"),
    re.compile(r"\b\d{1,2}[-/.]\d{1,2}[-/.](?:\d{4}|\d{2})\b"),
    re.compile(rf"\b(\d{{1,2}})(?:ST|ND|RD|TH)?(?: OF)? ({_MONTH}),? (\d{{4}})\b"),
    re.compile(rf"\b({_MONTH}) (\d{{1,2}})(?:ST|ND|RD|TH)?,? (\d{{4}})\b"),
]
_MONTH_YEAR = re.compile(rf"\b({_MONTH}),? (\d{{4}})\b")
_YEAR = re.compile(r"\b(?:IN|DURING|YEAR) ((?:19|20)\d{2})\b")

_NUM = r"(?:RM|MYR)?\s*(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
_BETWEEN = re.compile(rf"\bBETWEEN {_NUM} AND {_NUM}")
_COMPARATORS = {
    "OVER": ">",
    "ABOVE": ">",
    "MORE THAN": ">",
    "GREATER THAN": ">",
    "EXCEEDING": ">",
    "AT LEAST": ">=",
    "UNDER": "<",
    "BELOW": "<",
    "LESS THAN": "<",
    "CHEAPER THAN": "<",
    "AT MOST": "<=",
}
_COMPARE = re.compile(rf"\b({'|'.join(_COMPARATORS)}) {_NUM}")
_EXACT = re.compile(r"(?:\b(?:RM|MYR)\s*(\d[\d,]*(?:\.\d+)?)|\b(\d[\d,]*\.\d{2})\b)")


@dataclass(frozen=True)
class Filters:
    vendors: tuple[str, ...] = ()  # exact vendor strings from the records table, OR'ed
    date_from: str | None = None  # ISO, inclusive
    date_to: str | None = None  # ISO, inclusive
    amount: tuple[tuple[str, float], ...] = ()  # (operator, value), AND'ed

    @property
    def is_empty(self) -> bool:
        return not (self.vendors or self.date_from or self.amount)


def normalise_vendor(name: str) -> str:
    s = re.sub(r"\([^)]*\)?", " ", name.upper().replace("'", "").replace("&", " "))
    out: list[str] = []
    prev_single = False
    for tok in re.sub(r"[^A-Z0-9]+", " ", s).split():
        single = len(tok) == 1
        if single and prev_single:
            out[-1] += tok
        else:
            out.append(tok)
        prev_single = single
    while len(out) > 1 and out[-1] in _LEGAL_SUFFIXES:
        out.pop()
    return " ".join(out)


class VendorIndex:
    def __init__(self, vendors: Iterable[str]) -> None:
        self.by_key: dict[str, set[str]] = {}
        for v in vendors:
            key = normalise_vendor(v)
            if len(key) >= 3 and not set(key.split()) <= _GENERIC_WORDS:
                self.by_key.setdefault(key, set()).add(v)

    def match(self, question: str) -> tuple[str, ...]:
        q = normalise_vendor(question)
        padded, words = f" {q} ", q.split()
        found: set[str] = set()
        for key, names in self.by_key.items():
            if f" {key} " in padded or _squashed(key, words) or _fuzzy(key, words):
                found |= names
        return tuple(sorted(found))


def _squashed(key: str, words: list[str]) -> bool:
    target = key.replace(" ", "")
    return any(
        "".join(words[i:j]) == target
        for i in range(len(words))
        for j in range(i + 1, len(words) + 1)
        if target.startswith(words[i])
    )


def _ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def _fuzzy(key: str, words: list[str]) -> bool:
    if len(key) < FUZZY_MIN_CHARS:
        return False
    kw = key.split()
    for i in range(len(words) - len(kw) + 1):
        window = words[i : i + len(kw)]
        if _ratio(key, " ".join(window)) >= FUZZY_RATIO and all(
            _ratio(a, b) >= FUZZY_WORD_RATIO for a, b in zip(kw, window, strict=True)
        ):
            return True
    return False


def _number(s: str) -> float:
    return float(s.replace(",", ""))


def _extract_dates(q: str) -> tuple[str | None, str | None, str]:
    """-> (date_from, date_to, question with the date spans blanked out)."""
    ranges: list[tuple[str, str]] = []

    def take(m: re.Match[str], lo: str | None, hi: str | None) -> str:
        if lo and hi:
            ranges.append((lo, hi))
        return " " * len(m[0])

    def full(m: re.Match[str]) -> str:
        text = m[0]
        if m.re is _FULL_DATES[2]:
            text = f"{m[1]} {m[2]} {m[3]}"
        elif m.re is _FULL_DATES[3]:
            text = f"{m[1]} {m[2]}, {m[3]}"
        iso = parse_date_quiet(text)
        return take(m, iso, iso)

    def month(m: re.Match[str]) -> str:
        y, mo = int(m[2]), _MONTHS[m[1][:3]]
        last = calendar.monthrange(y, mo)[1]
        return take(m, f"{y:04}-{mo:02}-01", f"{y:04}-{mo:02}-{last:02}")

    for rx in _FULL_DATES:
        q = rx.sub(full, q)
    q = _MONTH_YEAR.sub(month, q)
    q = _YEAR.sub(lambda m: take(m, f"{m[1]}-01-01", f"{m[1]}-12-31"), q)
    if not ranges:
        return None, None, q
    return min(lo for lo, _ in ranges), max(hi for _, hi in ranges), q


def _extract_amounts(q: str) -> tuple[tuple[str, float], ...]:
    conds: list[tuple[str, float]] = []

    def between(m: re.Match[str]) -> str:
        a, b = sorted((_number(m[1]), _number(m[2])))
        conds.extend([(">=", a), ("<=", b)])
        return " " * len(m[0])

    def compare(m: re.Match[str]) -> str:
        conds.append((_COMPARATORS[m[1]], _number(m[2])))
        return " " * len(m[0])

    q = _BETWEEN.sub(between, q)
    q = _COMPARE.sub(compare, q)
    for m in _EXACT.finditer(q):
        x = _number(m[1] or m[2])
        conds.extend([(">=", round(x - 0.005, 3)), ("<=", round(x + 0.005, 3))])
    return tuple(conds)


def extract_filters(question: str, vendors: VendorIndex) -> Filters:
    q = " ".join(question.upper().split())
    date_from, date_to, rest = _extract_dates(q)
    return Filters(
        vendors=vendors.match(question),
        date_from=date_from,
        date_to=date_to,
        amount=_extract_amounts(rest),
    )


def allowed_ids(conn: sqlite3.Connection, f: Filters) -> list[str] | None:
    """Ids of high-value records that satisfy every filter; None when there is no filter."""
    if f.is_empty:
        return None
    where: list[str] = ["is_high_value = 1"]
    params: list[object] = []
    if f.vendors:
        where.append(f"vendor IN ({', '.join('?' * len(f.vendors))})")
        params.extend(f.vendors)
    if f.date_from:
        where.append("date BETWEEN ? AND ?")
        params.extend([f.date_from, f.date_to])
    for op, value in f.amount:
        if op not in (">", ">=", "<", "<="):
            raise ValueError(f"bad operator {op!r}")
        where.append(f"total {op} ?")
        params.append(value)
    sql = f"SELECT id FROM records WHERE {' AND '.join(where)} ORDER BY id"
    return [i for (i,) in conn.execute(sql, params)]
