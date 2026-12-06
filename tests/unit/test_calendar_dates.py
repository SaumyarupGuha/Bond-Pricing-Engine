"""Calendars, business-day conventions and month arithmetic."""

import json
from datetime import date

import pytest

from bondengine.calendar import calendar_from_mapping, get_calendar, known_calendars, register_calendar_file
from bondengine.conventions import BusinessDayConvention as BDC
from bondengine.dates import add_months, days_in_month, end_of_month, is_end_of_month, is_leap, parse_date
from bondengine.errors import UnsupportedConvention

IN = get_calendar("IN")


def test_weekends_and_fixed_national_holidays():
    assert not IN.is_business_day(date(2026, 1, 24))  # Saturday
    assert not IN.is_business_day(date(2026, 1, 26))  # Republic Day (Monday)
    assert not IN.is_business_day(date(2031, 8, 15))  # Independence Day, any year
    assert IN.is_business_day(date(2026, 1, 27))
    assert get_calendar("NULL").is_business_day(date(2026, 1, 24))
    assert get_calendar("weekends").name == "WEEKENDS"  # case-insensitive lookup


@pytest.mark.parametrize(
    "d,bdc,expected",
    [
        (date(2026, 1, 24), BDC.FOLLOWING, date(2026, 1, 27)),  # Sat -> Mon is a holiday -> Tue
        (date(2026, 1, 31), BDC.MODIFIED_FOLLOWING, date(2026, 1, 30)),  # would cross into Feb
        (date(2026, 1, 24), BDC.MODIFIED_FOLLOWING, date(2026, 1, 27)),
        (date(2026, 2, 1), BDC.PRECEDING, date(2026, 1, 30)),
        (date(2026, 3, 1), BDC.MODIFIED_PRECEDING, date(2026, 3, 2)),  # would cross into Feb
        (date(2026, 1, 24), BDC.UNADJUSTED, date(2026, 1, 24)),
        (date(2026, 1, 27), BDC.FOLLOWING, date(2026, 1, 27)),  # business day unchanged
    ],
)
def test_business_day_adjustment(d, bdc, expected):
    assert IN.adjust(d, bdc) == expected


def test_settlement_advance():
    assert IN.advance(date(2026, 12, 4), 1) == date(2026, 12, 7)  # Fri T+1 -> Mon
    assert IN.advance(date(2026, 1, 23), 1) == date(2026, 1, 27)  # skips holiday Monday
    assert IN.advance(date(2026, 1, 26), 0) == date(2026, 1, 27)  # T+0 on a holiday rolls
    assert IN.advance(date(2026, 1, 22), 2) == date(2026, 1, 27)
    with pytest.raises(ValueError):
        IN.advance(date(2026, 1, 22), -1)


def test_calendar_registry_errors_and_custom_files(tmp_path):
    with pytest.raises(UnsupportedConvention):
        get_calendar("MARS")
    with pytest.raises(UnsupportedConvention):
        calendar_from_mapping({"name": "X", "weekend": [0, 1, 2, 3, 4, 5, 6]})
    path = tmp_path / "xx.json"
    path.write_text(json.dumps({"name": "TESTCAL", "weekend": [4], "holidays": ["2027-03-03"]}))
    cal = register_calendar_file(path)
    assert "TESTCAL" in known_calendars()
    assert not cal.is_business_day(date(2027, 3, 3)) and not cal.is_business_day(date(2027, 3, 5))  # Friday weekend
    assert cal.is_business_day(date(2027, 3, 6))  # Saturday is a working day here


def test_add_months_clamps_and_end_of_month_rule():
    assert add_months(date(2024, 8, 31), 6) == date(2025, 2, 28)
    assert add_months(date(2024, 2, 29), 12) == date(2025, 2, 28)
    assert add_months(date(2025, 2, 28), 6, eom=True) == date(2025, 8, 31)
    assert add_months(date(2025, 2, 27), 6, eom=True) == date(2025, 8, 27)  # not a month end
    assert add_months(date(2025, 3, 31), -1) == date(2025, 2, 28)
    assert add_months(date(2025, 1, 15), -13) == date(2023, 12, 15)
    with pytest.raises(OverflowError):
        add_months(date(9999, 12, 1), 1)


def test_leap_and_month_helpers():
    assert is_leap(2000) and is_leap(2024) and not is_leap(1900) and not is_leap(2025)
    assert days_in_month(2024, 2) == 29 and days_in_month(2025, 2) == 28 and days_in_month(2025, 4) == 30
    assert is_end_of_month(date(2024, 2, 29)) and not is_end_of_month(date(2025, 2, 27))
    assert end_of_month(date(2025, 2, 3)) == date(2025, 2, 28)
    assert parse_date(" 2026-12-04 ") == date(2026, 12, 4)
    assert parse_date(date(2026, 1, 1)) == date(2026, 1, 1)
