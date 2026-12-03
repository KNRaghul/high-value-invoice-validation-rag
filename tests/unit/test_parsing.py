import logging

import pytest

from invoice_rag.parsing import clean_ocr, parse_date, parse_total

# Every date shape found when profiling the 987 SROIE labels, with a real example of each.
DATES = [
    ("25/12/2018", "2018-12-25"),  # dd/mm/yyyy (522 of 987)
    ("12-01-19", "2019-01-12"),  # dd-mm-yy
    ("29-12-2017", "2017-12-29"),  # dd-mm-yyyy
    ("18/11/18", "2018-11-18"),  # dd/mm/yy
    ("25 DEC 2018", "2018-12-25"),  # dd MON yyyy
    ("27/MAR/2018", "2018-03-27"),  # dd/MON/yyyy
    ("22 MAR 18", "2018-03-22"),  # dd MON yy
    ("28-FEB-2018", "2018-02-28"),  # dd-MON-yyyy
    ("1/8/2018", "2018-08-01"),  # d/m/yyyy
    ("23/2/2018", "2018-02-23"),  # dd/m/yyyy
    ("1/08/2017", "2017-08-01"),  # d/mm/yyyy
    ("2018-03-23", "2018-03-23"),  # ISO
    ("2018/03/27", "2018-03-27"),  # yyyy/mm/dd
    ("23.03.18", "2018-03-23"),  # dd.mm.yy
    ("(06/12/2016)", "2016-12-06"),  # bracketed
    ("OCT 3, 2016", "2016-10-03"),  # MON d, yyyy
    ("20180304", "2018-03-04"),  # yyyymmdd (19/20 prefix, valid)
    ("25032018", "2018-03-25"),  # ddmmyyyy
    ("04/02/2017", "2017-02-04"),  # ambiguous: day-first wins
    ("  25/12/2018 ", "2018-12-25"),  # surrounding whitespace
    ("25 december 2018", "2018-12-25"),  # full, lower-case month name
]


@pytest.mark.parametrize(("raw", "iso"), DATES)
def test_parse_date(raw: str, iso: str) -> None:
    assert parse_date(raw) == iso


@pytest.mark.parametrize(
    ("raw", "iso"),
    [("4/22/2018", "2018-04-22"), ("12/28/2017", "2017-12-28"), ("12/13/2016", "2016-12-13")],
)
def test_month_first_fallback_is_logged(
    raw: str, iso: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        assert parse_date(raw) == iso
    assert "month-first" in caplog.text


def test_eight_digits_starting_20_but_invalid_falls_back_to_ddmmyyyy() -> None:
    assert parse_date("20122018") == "2018-12-20"  # 2012-20-18 is invalid


@pytest.mark.parametrize("raw", ["", "N/A", "31/31/2018", "32/01/2018", "XX MAR 2018", "99999999"])
def test_unparseable_date_is_none_with_warning(raw: str, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        assert parse_date(raw) is None
    assert "unparseable date" in caplog.text


def test_none_date() -> None:
    assert parse_date(None) is None


@pytest.mark.parametrize(
    ("raw", "value"),
    [
        ("9.00", 9.0),
        ("327.00", 327.0),
        ("RM9.00", 9.0),
        ("RM 12.50", 12.5),
        ("rm 12.50", 12.5),
        ("$9.00", 9.0),
        ("$ 60.30", 60.3),
        ("1,007.50", 1007.5),
        ("7838.80", 7838.8),
        ("205.5", 205.5),
        ("-6.42", -6.42),
        ("20", 20.0),
        (" 9.00 ", 9.0),
    ],
)
def test_parse_total(raw: str, value: float) -> None:
    assert parse_total(raw) == value


@pytest.mark.parametrize("raw", [None, "", "   "])
def test_empty_total_is_none_without_warning(
    raw: str | None, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        assert parse_total(raw) is None
    assert caplog.text == ""


@pytest.mark.parametrize("raw", ["abc", "9.00.1", "RM", "9 00"])
def test_junk_total_is_none_with_warning(raw: str, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        assert parse_total(raw) is None
    assert "unparseable total" in caplog.text


def test_clean_ocr() -> None:
    assert clean_ocr(["  MR D.I.Y.  (M)  SDN BHD ", "", "   ", "TOTAL\t 9.00"]) == (
        "MR D.I.Y. (M) SDN BHD\nTOTAL 9.00"
    )
    assert clean_ocr([]) == ""


def test_parse_date_quiet_parses_the_same_without_warnings(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from invoice_rag.parsing import parse_date_quiet

    with caplog.at_level(logging.DEBUG):
        assert parse_date_quiet("4/22/2018") == "2018-04-22"
        assert parse_date_quiet("31/02/2018") is None
        assert parse_date_quiet("25/12/2018") == parse_date("25/12/2018")
    assert caplog.records == []
    with caplog.at_level(logging.WARNING):  # the filter is scoped: parse_date still warns after
        assert parse_date("31/02/2018") is None
    assert [r.getMessage() for r in caplog.records] == ["unparseable date '31/02/2018'"]
