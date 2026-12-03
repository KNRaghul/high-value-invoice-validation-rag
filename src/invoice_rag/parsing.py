"""Deterministic normalisation of SROIE label strings (totals, dates, OCR text)."""

import logging
import re
from contextvars import ContextVar
from datetime import date

log = logging.getLogger(__name__)
_quiet: ContextVar[bool] = ContextVar("parse_date_quiet", default=False)
# Drops parse_date's warnings while parse_date_quiet runs (per thread and task: a ContextVar).
log.addFilter(lambda record: not _quiet.get())

_MONTHS = {
    m: i
    for i, m in enumerate(
        ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1
    )
}


def parse_total(raw: str | None) -> float | None:
    """'9.00', 'RM 9.00', '$9.00', '1,007.50', '-6.42' -> float. Empty or junk -> None."""
    if raw is None or not raw.strip():
        return None
    s = re.sub(r"^(RM|\$)\s*", "", raw.strip(), flags=re.IGNORECASE).replace(",", "")
    if not re.fullmatch(r"-?\d+(\.\d+)?", s):
        log.warning("unparseable total %r", raw)
        return None
    return round(float(s), 2)


def _iso(year: int, month: int, day: int) -> str | None:
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def _year(y: str) -> int:
    return 2000 + int(y) if len(y) == 2 else int(y)


def parse_date(raw: str | None) -> str | None:
    """Receipt date -> ISO 'YYYY-MM-DD', reading numeric dates day-first (Malaysian convention).

    Fallbacks (each logged): month-first when day-first is impossible ('4/22/2018');
    8-digit dates are YYYYMMDD when they start with 19/20 and are valid, else DDMMYYYY.
    Unparseable -> None with a warning.
    """
    if raw is None:
        return None
    s = raw.strip().strip("()").strip().upper()
    result: str | None = None
    if m := re.fullmatch(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", s):
        result = _iso(int(m[1]), int(m[2]), int(m[3]))
    elif m := re.fullmatch(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{4}|\d{2})", s):
        day, month, year = int(m[1]), int(m[2]), _year(m[3])
        result = _iso(year, month, day)
        if result is None and (result := _iso(year, day, month)) is not None:
            log.warning("date %r is impossible day-first; read month-first as %s", raw, result)
    elif m := re.fullmatch(r"(\d{1,2})[-/ ]([A-Z]{3})[A-Z]*[-/ ](\d{4}|\d{2})", s):
        result = _iso(_year(m[3]), _MONTHS.get(m[2], 0), int(m[1]))
    elif m := re.fullmatch(r"([A-Z]{3})[A-Z]* (\d{1,2}),? (\d{4})", s):
        result = _iso(int(m[3]), _MONTHS.get(m[1], 0), int(m[2]))
    elif re.fullmatch(r"\d{8}", s):
        if s[:2] in ("19", "20"):
            result = _iso(int(s[:4]), int(s[4:6]), int(s[6:]))
        if result is None:
            result = _iso(int(s[4:]), int(s[2:4]), int(s[:2]))
    if result is None:
        log.warning("unparseable date %r", raw)
    return result


def parse_date_quiet(raw: str | None) -> str | None:
    """``parse_date`` without its warnings. For user and model text (questions, answers), where a
    date-like span that does not parse is ordinary input, and logging it would copy question text
    into WARNING logs. Receipt labels keep using ``parse_date``, whose warnings flag data issues."""
    token = _quiet.set(True)
    try:
        return parse_date(raw)
    finally:
        _quiet.reset(token)


def clean_ocr(lines: list[str]) -> str:
    """Trim each OCR line, collapse inner whitespace, drop empty lines, join with newlines."""
    return "\n".join(c for c in (" ".join(line.split()) for line in lines) if c)
