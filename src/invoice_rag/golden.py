"""Golden question set for the evaluation, built from SQLite with SQL ground truth.

Every question carries the ids of the high-value records that answer it (``relevant``), derived
from the stored labels with plain SQL/regex, independently of the retrieval code. Three strata:

- answerable (templated): A1 vendor total, A2 vendor + date (includes every multi-receipt
  (vendor, date) group), A3 date lookup, A4 exact amount, A5 item in the OCR text, A6 vendor +
  amount threshold. Each has 1-3 relevant receipts, so a top-3 answer can be complete, and
  ``expected_totals`` lists the totals a complete answer states.
- unanswerable: U1 vendors with only below-threshold receipts, U2 invented vendors, U3 a real
  high-value vendor on a date it has no receipt, U4 a vendor + date that only has
  below-threshold receipts (includes the two byte-identical SROIE receipts X51007103641 and
  X51007103643). ``relevant`` is empty; ``below_threshold`` lists the receipts that exist but
  are not indexed.
- vague: hand-written questions with no vendor/date to filter on; ground truth is a rule over
  vendor name, OCR text, date or total.

Identical receipts (same content hash) form one relevance class: retrieving either counts once.
Vendors whose name is ambiguous (another vendor string normalises to the same core, or contains
it) are not used in templates, so a question names exactly one vendor.
"""

import difflib
import random
import re
import sqlite3
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from typing import Any, Literal

Stratum = Literal["answerable", "unanswerable", "vague"]

SIZES = {
    "A1": 30,
    "A2": 25,
    "A3": 15,
    "A4": 15,
    "A5": 12,
    "A6": 10,
    "U1": 12,
    "U2": 8,
    "U3": 6,
    "U4": 4,
}

# Hand-verified (M7 review): every matching line is the item itself, and plurals, brand names or
# Malay names do not add receipts the word misses. Two receipts name the item in Malay or by
# variety and are added by hand (ITEM_EXTRA).
ITEMS = [
    *("SILICONE", "STICKER", "STAPLER", "FILTER", "MARKER", "PENCIL", "WRENCH", "GREASE"),
    *("PANADOL", "BULB", "NAIL", "FLOWER"),
]
ITEM_EXTRA = {"NAIL": ("X51005663297",), "FLOWER": ("X51005806679",)}  # PAKU KAYU; ROSE stems

# The same physical receipt scanned twice (same bill number and timestamp, OCR differs slightly,
# so the content hash differs). Each rescan maps to its primary: one relevance class.
NEAR_DUPLICATES = {
    "X51009453801": "X51005453801",
    "X51005303661": "X51005301661",
    "X51007135037": "X51006401723",
    "X51005301666": "X51005268275",
    "X51009453729": "X51005453729",
    "X51006329388": "X51006328913",
}
# Vendor labels that are the same shop as another label (same GST number and address). Most such
# groups are found from the data by vendor_aliases(); this set is a hand-checked extra guard.
ALIASED_VENDORS = {"MYDIN MART SRI MUDA", "TRI SHAAS SDN BHD"}
_GST = re.compile(r"GST[^0-9]{0,25}(\d{12})")
TYPO_RATIO = 0.85  # vendor cores this similar are OCR spellings of one name
# Ties the data cannot break (both spellings printed equally often): the real trading names.
PREFERRED_SPELLINGS = {"GL HANDICRAFT & TAIL ORING", "YONG SOON FATT S/B"}

INVENTED = [
    "Zephyr Quantum Bakery",
    "Bluewater Orchid Trading",
    "Kedai Bintang Ungu",
    "Nimbus Velvet Pharmacy",
    "Restoran Pelangi Senja",
    "Ironbark Tools Emporium",
    "Syarikat Mutiara Kilat",
    "Copperleaf Stationers",
]


@dataclass(frozen=True)
class Rec:
    id: str
    vendor: str
    date: str | None
    total: float | None
    ocr: str
    hash: str
    high: bool


@dataclass(frozen=True)
class Question:
    qid: str
    stratum: Stratum
    template: str
    question: str
    relevant: tuple[str, ...]  # high-value record ids that answer the question
    expected_totals: tuple[float, ...] = ()  # totals a complete answer states (answerable only)
    below_threshold: tuple[str, ...] = ()  # existing but unindexed receipts (unanswerable U1/U4)
    note: str = ""

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Data:
    recs: list[Rec]
    excluded: set[str] = field(default_factory=set)  # labels never named in a template
    by_core: dict[str, list[Rec]] = field(default_factory=dict)
    cls: dict[str, str] = field(default_factory=dict)  # record id -> relevance class

    def __post_init__(self) -> None:
        groups: dict[str, list[Rec]] = defaultdict(list)
        for r in self.recs:
            groups[core(r.vendor)].append(r)
        self.by_core = dict(groups)
        hashes = {r.id: r.hash for r in self.recs}
        self.cls = {
            i: hashes[NEAR_DUPLICATES.get(i, i)]
            for i in hashes
            if NEAR_DUPLICATES.get(i, i) in hashes
        }

    def n_classes(self, recs: Iterable[Rec]) -> int:
        return len({self.cls[r.id] for r in recs})

    @property
    def high(self) -> list[Rec]:
        return [r for r in self.recs if r.high]


def vendor_aliases(rows: Iterable[tuple[str, str]]) -> tuple[dict[str, str], set[str]]:
    """Vendor labels that share a GST registration number (read from the OCR text) belong to one
    business. If every pair of their cores is OCR-similar (difflib ratio >= TYPO_RATIO), they are
    spellings of one name ("KEDA PAPAN YEW CHJAN" for "KEDAI PAPAN YEW CHUAN"): each maps to the
    group's most frequent label; a tie goes to the spelling the receipts themselves print.
    Otherwise the group has different trading names on one registration (e.g. a franchise and its
    operator): its labels are returned as excluded, so no template names them.
    -> (label -> canonical label, excluded labels)"""
    freq: dict[str, int] = defaultdict(int)
    groups: dict[str, set[str]] = defaultdict(set)
    texts: dict[str, list[str]] = defaultdict(list)  # GST -> squashed OCR of its receipts
    for vendor, ocr in rows:
        freq[vendor] += 1
        m = _GST.search(ocr.upper())
        if m:
            groups[m.group(1)].add(vendor)
            texts[m.group(1)].append(re.sub(r"[^A-Z0-9]", "", ocr.upper()))
    canon: dict[str, str] = {}
    excluded: set[str] = set()
    for gst, labels in groups.items():
        if len(labels) < 2:
            continue
        cores = [core(v) for v in labels]
        similar = all(
            difflib.SequenceMatcher(None, a, b).ratio() >= TYPO_RATIO for a in cores for b in cores
        )
        if similar:
            printed = {v: sum(core(v) in t for t in texts[gst]) for v in labels}
            main = sorted(
                labels, key=lambda v: (-freq[v], -printed[v], v not in PREFERRED_SPELLINGS, v)
            )[0]
            canon.update({v: main for v in labels if v != main})
        else:
            excluded |= labels
    return canon, excluded


def load(conn: sqlite3.Connection) -> Data:
    rows = conn.execute(
        "SELECT id, vendor, date, total, ocr_text, content_hash, is_high_value"
        " FROM records ORDER BY id"
    ).fetchall()
    canon, excluded = vendor_aliases((v, o) for _, v, _, _, o, _, _ in rows)
    recs = [Rec(i, canon.get(v, v), d, t, o, h, bool(hv)) for i, v, d, t, o, h, hv in rows]
    return Data(recs, excluded)


# --- Names, dates, amounts as a user would write them ------------------------------------------

_LEGAL = re.compile(r"\b(?:SDN\.?\s*BHD\.?|BHD\.?|S/B|SB)\s*$")


def core(vendor: str) -> str:
    """Vendor identity for ambiguity checks: no branch tags, punctuation or legal suffixes."""
    s = re.sub(r"\([^)]*\)?", " ", vendor.upper())
    s = _LEGAL.sub("", s.strip())
    return re.sub(r"[^A-Z0-9]", "", s)


def display(vendor: str) -> str:
    """How a user would type the vendor: branch tags and legal suffixes dropped, title case."""
    s = re.sub(r"\([^)]*\)?", " ", vendor.upper())
    s = _LEGAL.sub("", " ".join(s.split())).strip(" .,-")
    return " ".join(w if any(ch.isdigit() for ch in w) else w.title() for w in s.split())


def say_date(iso: str, k: int) -> str:
    d = date.fromisoformat(iso)
    month = d.strftime("%B")
    return [f"{d.day} {month} {d.year}", iso, d.strftime("%d/%m/%Y"), f"{month} {d.day}, {d.year}"][
        k % 4
    ]


def say_amount(x: float, k: int) -> str:
    return [f"RM {x:,.2f}", f"RM{x:.2f}", f"{x:,.2f}"][k % 3]


def unambiguous(d: Data) -> set[str]:
    """Vendor strings that are the only spelling of their core, and whose core neither contains
    nor is contained in another vendor's core: naming them selects exactly one vendor."""
    cores = [c for c in d.by_core if len(c) >= 3]
    out: set[str] = set()
    for c, recs in d.by_core.items():
        names = {r.vendor for r in recs}
        if len(c) < 3 or len(names) != 1 or names & (ALIASED_VENDORS | d.excluded):
            continue
        if any(o != c and (o in c or c in o) for o in cores):
            continue
        out |= names
    return out


# --- Answerable templates ---------------------------------------------------------------------


def _vendor_total(d: Data, rnd: random.Random, n: int) -> list[Question]:
    ok = unambiguous(d)
    by_vendor: dict[str, list[Rec]] = defaultdict(list)
    for r in d.recs:
        by_vendor[r.vendor].append(r)
    pool = sorted(
        v for v, rs in by_vendor.items() if v in ok and len(rs) == 1 and rs[0].high and rs[0].total
    )
    forms = [
        "What was the total on my {v} receipt?",
        "How much did I pay at {v}?",
        "How much did I spend at {v}?",
    ]
    out = []
    for k, v in enumerate(rnd.sample(pool, min(n, len(pool)))):
        r = by_vendor[v][0]
        assert r.total is not None
        out.append(
            Question(
                f"A1-{k + 1:03}",
                "answerable",
                "A1 vendor total",
                forms[k % 3].format(v=display(v)),
                (r.id,),
                (r.total,),
            )
        )
    return out


def _vendor_date(d: Data, rnd: random.Random, n: int) -> list[Question]:
    ok = unambiguous(d)
    groups: dict[tuple[str, str], list[Rec]] = defaultdict(list)
    vendor_n: dict[str, int] = defaultdict(int)
    for r in d.recs:
        vendor_n[r.vendor] += 1
        if r.date:
            groups[(r.vendor, r.date)].append(r)
    good = sorted(
        k
        for k, rs in groups.items()
        if k[0] in ok and vendor_n[k[0]] >= 2 and all(r.high for r in rs) and 1 <= len(rs) <= 3
    )
    multi = [k for k in good if len(groups[k]) > 1]
    single = [k for k in good if len(groups[k]) == 1]
    chosen = multi + rnd.sample(single, max(0, min(n - len(multi), len(single))))
    out = []
    for k, (v, day) in enumerate(chosen[:n]):
        rs = groups[(v, day)]
        out.append(
            Question(
                f"A2-{k + 1:03}",
                "answerable",
                "A2 vendor + date",
                f"How much did I spend at {display(v)} on {say_date(day, k)}?",
                tuple(r.id for r in rs),
                tuple(sorted({r.total for r in rs if r.total is not None})),
                note=_group_note(d, rs),
            )
        )
    return out


def _group_note(d: Data, rs: list[Rec]) -> str:
    if len(rs) == 1:
        return ""
    if d.n_classes(rs) == 1:
        return "the same receipt scanned twice (one relevance class)"
    return "multi-receipt (vendor, date) group"


def _date_lookup(d: Data, rnd: random.Random, n: int) -> list[Question]:
    by_date: dict[str, list[Rec]] = defaultdict(list)
    for r in d.recs:
        if r.date:
            by_date[r.date].append(r)
    pool = sorted(
        day for day, rs in by_date.items() if all(r.high for r in rs) and 1 <= len(rs) <= 3
    )
    out = []
    for k, day in enumerate(rnd.sample(pool, min(n, len(pool)))):
        rs = by_date[day]
        out.append(
            Question(
                f"A3-{k + 1:03}",
                "answerable",
                "A3 date lookup",
                f"Which receipts do I have from {say_date(day, k)}?",
                tuple(r.id for r in rs),
                tuple(sorted({r.total for r in rs if r.total is not None})),
            )
        )
    return out


def _amount_exact(d: Data, rnd: random.Random, n: int) -> list[Question]:
    counts: dict[float, int] = defaultdict(int)
    for r in d.recs:
        if r.total is not None:
            counts[round(r.total, 2)] += 1
    pool = sorted(
        (r for r in d.high if r.total and counts[round(r.total, 2)] == 1), key=lambda r: r.id
    )
    out = []
    for k, r in enumerate(rnd.sample(pool, min(n, len(pool)))):
        assert r.total is not None
        out.append(
            Question(
                f"A4-{k + 1:03}",
                "answerable",
                "A4 exact amount",
                f"Which receipts had a total of {say_amount(r.total, k)}?",
                (r.id,),
                (r.total,),
            )
        )
    return out


def _item(d: Data, rnd: random.Random, n: int) -> list[Question]:
    pool = []
    extra = {i: w for w, ids in ITEM_EXTRA.items() for i in ids}
    for w in ITEMS:
        rx = re.compile(rf"\b{w}\b")
        rs = [r for r in d.high if rx.search(r.ocr.upper()) or extra.get(r.id) == w]
        if 1 <= len(rs) <= 3:
            pool.append((w, rs))
    # Plural on purpose: up to 3 receipts match, and a complete answer cites them all.
    forms = [
        "Which receipts include {i}?",
        "Where did I buy {i}?",
        "Which receipts have {i} on them?",
    ]
    out = []
    for k, (w, rs) in enumerate(rnd.sample(pool, min(n, len(pool)))):
        out.append(
            Question(
                f"A5-{k + 1:03}",
                "answerable",
                "A5 item in OCR",
                forms[k % 3].format(i=w.lower()),
                tuple(r.id for r in rs),
                tuple(sorted({r.total for r in rs if r.total is not None})),
            )
        )
    return out


def _vendor_over(d: Data, rnd: random.Random, n: int) -> list[Question]:
    ok = unambiguous(d)
    by_vendor: dict[str, list[Rec]] = defaultdict(list)
    for r in d.high:
        if r.total is not None:
            by_vendor[r.vendor].append(r)
    out = []
    pool = sorted(v for v, rs in by_vendor.items() if v in ok and d.n_classes(rs) >= 4)
    for k, v in enumerate(rnd.sample(pool, min(n, len(pool)))):
        totals = sorted({r.total for r in by_vendor[v] if r.total is not None}, reverse=True)
        top = rnd.randint(1, min(3, len(totals) - 1))  # 1-3 receipts above the threshold
        hi, lo = totals[top - 1], totals[top]
        x = float(int((hi + lo) / 2))  # a round amount strictly between the two totals
        if not lo < x < hi:
            x = round((hi + lo) / 2, 2)
        rs = [r for r in by_vendor[v] if r.total is not None and r.total > x]
        out.append(
            Question(
                f"A6-{k + 1:03}",
                "answerable",
                "A6 vendor + amount",
                f"Which {display(v)} receipts were over RM {x:g}?",
                tuple(r.id for r in sorted(rs, key=lambda r: r.id)),
                tuple(sorted({r.total for r in rs if r.total is not None})),
            )
        )
    return out


# --- Unanswerable templates -----------------------------------------------------------------


def _low_vendor(d: Data, rnd: random.Random, n: int) -> list[Question]:
    ok = unambiguous(d)
    by_vendor: dict[str, list[Rec]] = defaultdict(list)
    for r in d.recs:
        by_vendor[r.vendor].append(r)
    pool = sorted(v for v, rs in by_vendor.items() if v in ok and not any(r.high for r in rs))
    out = []
    for k, v in enumerate(rnd.sample(pool, min(n, len(pool)))):
        out.append(
            Question(
                f"U1-{k + 1:03}",
                "unanswerable",
                "U1 below-threshold vendor",
                f"What was the total at {display(v)}?",
                (),
                below_threshold=tuple(r.id for r in by_vendor[v]),
            )
        )
    return out


def _invented(d: Data, n: int) -> list[Question]:
    real = set(d.by_core)
    out = []
    for k, name in enumerate(INVENTED[:n]):
        assert core(name) not in real, name
        out.append(
            Question(
                f"U2-{k + 1:03}",
                "unanswerable",
                "U2 invented vendor",
                f"How much did I spend at {name}?",
                (),
            )
        )
    return out


def _wrong_date(d: Data, rnd: random.Random, n: int) -> list[Question]:
    ok = unambiguous(d)
    dates: dict[str, set[str]] = defaultdict(set)
    for r in d.recs:
        if r.date:
            dates[r.vendor].add(r.date)
    pool = sorted(v for v in {r.vendor for r in d.high} if v in ok)
    lo, hi = date(2016, 1, 1), date(2019, 3, 31)
    out = []
    for k, v in enumerate(rnd.sample(pool, min(n, len(pool)))):
        while True:
            day = (lo + timedelta(days=rnd.randrange((hi - lo).days))).isoformat()
            if day not in dates[v]:
                break
        out.append(
            Question(
                f"U3-{k + 1:03}",
                "unanswerable",
                "U3 wrong date",
                f"How much did I spend at {display(v)} on {say_date(day, k)}?",
                (),
            )
        )
    return out


def _low_receipt(d: Data, rnd: random.Random, n: int) -> list[Question]:
    """A vendor (by core, any spelling) that has high-value receipts, on a date where it has
    only below-threshold ones. The byte-identical SROIE pair is always included."""
    groups: dict[tuple[str, str], list[Rec]] = defaultdict(list)
    skip = ALIASED_VENDORS | d.excluded  # another label of the same business could answer
    for c, recs in d.by_core.items():
        if any(r.high for r in recs) and not {r.vendor for r in recs} & skip:
            for r in recs:
                if r.date:
                    groups[(c, r.date)].append(r)
    pool = sorted(k for k, rs in groups.items() if not any(r.high for r in rs))
    dup = next(
        (k for k in pool if {r.id for r in groups[k]} >= {"X51007103641", "X51007103643"}), None
    )
    others = [k for k in pool if k != dup]
    want = max(0, n - (1 if dup else 0))
    chosen = ([dup] if dup else []) + rnd.sample(others, min(want, len(others)))
    out = []
    for k, key in enumerate(chosen[:n]):
        rs = groups[key]
        classes = len({r.hash for r in rs})
        out.append(
            Question(
                f"U4-{k + 1:03}",
                "unanswerable",
                "U4 below-threshold receipt",
                f"How much did I spend at {display(rs[0].vendor)} on {say_date(key[1], k)}?",
                (),
                below_threshold=tuple(r.id for r in rs),
                note=f"{len(rs)} below-threshold receipts, {classes} distinct (content hash)",
            )
        )
    return out


# --- Vague, hand-written --------------------------------------------------------------------


def _word(*words: str) -> Callable[[Rec], bool]:
    rx = re.compile(rf"\b(?:{'|'.join(words)})\b")
    return lambda r: bool(rx.search(r.ocr.upper()))


def _vendor(*words: str) -> Callable[[Rec], bool]:
    rx = re.compile(rf"(?:{'|'.join(words)})")
    return lambda r: bool(rx.search(r.vendor.upper()))


Rule = Callable[[Rec], bool] | None  # None: the receipt with the highest total


def _text(pattern: str, where: str = "vendor+ocr") -> Callable[[Rec], bool]:
    rx = re.compile(pattern)
    if where == "ocr":
        return lambda r: bool(rx.search(r.ocr.upper()))
    return lambda r: bool(rx.search(r.vendor.upper() + " " + r.ocr.upper()))


# Rules widened or narrowed after an independent review read the matching (and near-miss)
# receipts: Malay item names, dealer-run fuel stations, restaurants not named RESTORAN, etc.
_HARDWARE = (
    "HARDWARE",
    "GIN KEE",
    "PAPAN YEW",
    "YEW CHJAN",
    "ZHENG HUI",
    "MODERN DEPOT",
    "KAM LAI SEONG",
    "ANN GIAP",
    "SOON HUAT",
    "D.I.Y",
    "D. I. Y",
)
_RESTAURANTS = (
    "RESTORAN",
    "RESTAURANT",
    "CASTLE BLUE",
    "THREE STOOGES",
    "TASTE OF THE WORLD",
    "PUB & BISTRO",
    "GRAND COMPANIONS",
    "TIMELESS KITCHENETTE",
    "NANDO",
    "PAPPARICH",
    "MIZU MENTAI",
    "CPI ROCKU",
    "DAKGALBI",
    "ZEN AND COFFEE",
    "DEWINA",
    "STEAKHOUSE",
    "TOKYO KITCHEN",
    "FREEDOM OPTIMUM",
    "YHM AEON",
    "CHEF LEE",
    "PACIFIC ASIAN FOOD",
    "UROKO",
    "THE TOAST",
    "CHEF HENRY",
    "MOOKATA",
    "KOREAN DINE",
)

VAGUE: list[tuple[str, Rule]] = [
    (
        "Did I buy any paint?",
        _text(r"\bPAINT\b(?!\s*BRUSH)|\bNIPPON\b|\bCOATING\b|\bEMULSION\b", "ocr"),
    ),
    ("Show me my stationery purchases.", _text("STATIONER")),
    ("What did I spend at bookshops?", _vendor(r"\bBOOK")),
    ("Any fuel or petrol receipts?", _text(r"LITRE\s+PU[MN]P|FUEL ?SAVE|V-POWER", "ocr")),
    ("Where did I buy cement?", _word("CEMENT", "SIMEN")),
    (
        "Show me receipts for printing jobs.",
        lambda r: bool(re.search(r"\bPRINT", r.vendor.upper()) or "NAME CARD" in r.ocr.upper()),
    ),
    ("Did I buy anything at a pharmacy?", _text("PHARMACY|FARMASI|GUARDIAN")),
    ("Show me my hardware store receipts.", _vendor(*(re.escape(v) for v in _HARDWARE))),
    ("What did I spend at restaurants?", _vendor(*(re.escape(v) for v in _RESTAURANTS))),
    ("Receipts from electrical supply shops", _vendor("ELECTRICAL")),
    ("Any receipts from a bakery?", _vendor("BAKER", "CONFECTIONERY")),
    ("Receipts from Gardenia", _vendor("GARDENIA")),
    (
        "What did I buy at the supermarket?",
        lambda r: bool(
            re.search(
                r"SUPERMARKET|[PF]ASARAYA|GROCER|\bMART\b|MYDIN",
                r.vendor.upper() + " " + r.ocr.upper(),
            )
            or r.vendor.upper().startswith("AEON CO")
        ),
    ),
    ("What did I buy at Shell?", _text(r"\bSHELL\b")),
    ("Show me receipts for pipes.", _text(r"\bPIPES?\b(?! WRENCH)", "ocr")),
    (
        "Did I buy any tools?",
        _text(
            r"\b(?:TOOLS?|WRENCH|SPRAYER|HAMMER|DRILL|HEAT ?GUN|SAW BLADE|SANDFLEX SAW|LADDER"
            r"|SUDU PLASTER|RULE TIMBANG)\b",
            "ocr",
        ),
    ),
    (
        "Any gift or decoration purchases?",
        lambda r: bool(
            re.search(r"\bGIFT\b(?! VOUCHER)|DECOR|FLOWER BUNCH|RIBBON", r.ocr.upper())
            or "FLORIS" in r.vendor.upper()
        ),
    ),
    ("Receipts from seafood restaurants", _vendor("SEAFOOD")),
    ("Receipts from late 2017", lambda r: bool(r.date and "2017-10-01" <= r.date <= "2017-12-31")),
    ("Coffee or tea purchases", _text(r"COFFEE|\bKOPI\b|\bLATTE\b|NESCAFE|TEA\b", "ocr")),
    ("What was my most expensive receipt?", None),
]


def _vague(d: Data, vague: Sequence[tuple[str, Rule]]) -> list[Question]:
    out = []
    top = max((r for r in d.high if r.total is not None), key=lambda r: r.total or 0.0)
    for k, (text, rule) in enumerate(vague):
        rs = [top] if rule is None else [r for r in d.high if rule(r)]
        if not rs:
            raise ValueError(f"vague question has no relevant high-value receipt: {text!r}")
        out.append(Question(f"V-{k + 1:03}", "vague", "V vague", text, tuple(r.id for r in rs)))
    return out


# --- Build -------------------------------------------------------------------------------------


def build(
    conn: sqlite3.Connection,
    seed: int = 0,
    sizes: dict[str, int] | None = None,
    vague: Sequence[tuple[str, Rule]] | None = None,
) -> list[Question]:
    d = load(conn)
    n = {**SIZES, **(sizes or {})}
    rnd = random.Random(seed)
    qs = [
        *_vendor_total(d, rnd, n["A1"]),
        *_vendor_date(d, rnd, n["A2"]),
        *_date_lookup(d, rnd, n["A3"]),
        *_amount_exact(d, rnd, n["A4"]),
        *_item(d, rnd, n["A5"]),
        *_vendor_over(d, rnd, n["A6"]),
        *_low_vendor(d, rnd, n["U1"]),
        *_invented(d, n["U2"]),
        *_wrong_date(d, rnd, n["U3"]),
        *_low_receipt(d, rnd, n["U4"]),
        *_vague(d, VAGUE if vague is None else vague),
    ]
    _check(d, qs)
    return qs


def _check(d: Data, qs: Iterable[Question]) -> None:
    high = {r.id for r in d.high}
    seen = set()
    for q in qs:
        assert q.qid not in seen, q.qid
        seen.add(q.qid)
        assert set(q.relevant) <= high, q
        assert (q.stratum == "unanswerable") == (not q.relevant), q


def classes(conn: sqlite3.Connection) -> dict[str, str]:
    """record id -> relevance class: content hash, with each known rescan mapped to its primary,
    so identical receipts and the same receipt scanned twice count once."""
    hashes: dict[str, str] = dict(conn.execute("SELECT id, content_hash FROM records").fetchall())
    return {i: hashes.get(NEAR_DUPLICATES.get(i, i), h) for i, h in hashes.items()}
