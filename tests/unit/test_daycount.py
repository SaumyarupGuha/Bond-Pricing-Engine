"""Day-count conventions against hand-computed values (ISDA 2006 / ICMA 251)."""

from datetime import date

import pytest

from bondengine.conventions import DayCount, parse_bdc, parse_day_count, parse_frequency
from bondengine.daycount import get_day_counter, year_fraction
from bondengine.errors import UnsupportedConvention

D = date


def test_act_360_and_act_365f():
    assert year_fraction(DayCount.ACT_360, D(2026, 1, 1), D(2026, 1, 31)) == 30 / 360
    assert year_fraction(DayCount.ACT_365F, D(2024, 1, 1), D(2025, 1, 1)) == 366 / 365


def test_act_act_isda_splits_by_calendar_year():
    # 2023-11-15 -> 2024-03-15: 47 days in 2023 (/365) + 74 days in leap 2024 (/366)
    got = year_fraction(DayCount.ACT_ACT_ISDA, D(2023, 11, 15), D(2024, 3, 15))
    assert got == pytest.approx(47 / 365 + 74 / 366, abs=1e-15)
    # whole years count as exactly 1 each
    assert year_fraction(DayCount.ACT_ACT_ISDA, D(2020, 1, 1), D(2023, 1, 1)) == pytest.approx(3.0, abs=1e-15)


def test_icma_regular_period_is_exactly_one_over_frequency():
    assert year_fraction(DayCount.ACT_ACT_ICMA, D(2024, 1, 15), D(2024, 7, 15), D(2024, 1, 15), D(2024, 7, 15)) == 0.5
    q = year_fraction(DayCount.ACT_ACT_ICMA, D(2024, 1, 15), D(2024, 4, 15), D(2024, 1, 15), D(2024, 4, 15))
    assert q == 0.25


def test_icma_short_stub_uses_notional_reference_period():
    got = year_fraction(DayCount.ACT_ACT_ICMA, D(2024, 3, 1), D(2024, 7, 15), D(2024, 1, 15), D(2024, 7, 15))
    assert got == pytest.approx(0.5 * 136 / 182, abs=1e-15)


def test_icma_long_front_stub_splits_into_notional_periods():
    # 2023-11-01 -> 2024-07-15 against ref (2024-01-15, 2024-07-15):
    # 75 days of the notional period 2023-07-15..2024-01-15 (184 days) + one full period
    got = year_fraction(DayCount.ACT_ACT_ICMA, D(2023, 11, 1), D(2024, 7, 15), D(2024, 1, 15), D(2024, 7, 15))
    assert got == pytest.approx(0.5 * 75 / 184 + 0.5, abs=1e-15)


def test_icma_long_back_stub():
    # ref (2025-01-15, 2025-07-15); d2 beyond ref end -> full period + fraction of next notional
    got = year_fraction(DayCount.ACT_ACT_ICMA, D(2025, 1, 15), D(2025, 9, 30), D(2025, 1, 15), D(2025, 7, 15))
    assert got == pytest.approx(0.5 + 0.5 * 77 / 184, abs=1e-15)


def test_icma_invalid_reference_raises():
    with pytest.raises(ValueError):
        year_fraction(DayCount.ACT_ACT_ICMA, D(2024, 3, 1), D(2024, 7, 15), D(2024, 7, 15), D(2024, 1, 15))


def test_icma_settlement_inside_later_notional_period_of_long_back_stub():
    """Regression (found by Hypothesis): annual bond whose final period is
    2003-01-01 -> 2005-01-01 (ref 2003-01-01..2004-01-01), settled 2004-03-01.
    Remaining = 306 of the 366 days of notional period 2004-01-01..2005-01-01."""
    got = year_fraction(DayCount.ACT_ACT_ICMA, D(2004, 3, 1), D(2005, 1, 1), D(2003, 1, 1), D(2004, 1, 1))
    assert got == pytest.approx(306 / 366, abs=1e-15)
    # exactly on the notional boundary: one full notional period remains
    assert year_fraction(DayCount.ACT_ACT_ICMA, D(2004, 1, 1), D(2005, 1, 1), D(2003, 1, 1), D(2004, 1, 1)) == 1.0
    # and accrual from the stub start across the boundary is still additive
    whole = year_fraction(DayCount.ACT_ACT_ICMA, D(2003, 1, 1), D(2005, 1, 1), D(2003, 1, 1), D(2004, 1, 1))
    part1 = year_fraction(DayCount.ACT_ACT_ICMA, D(2003, 1, 1), D(2004, 3, 1), D(2003, 1, 1), D(2004, 1, 1))
    part2 = year_fraction(DayCount.ACT_ACT_ICMA, D(2004, 3, 1), D(2005, 1, 1), D(2003, 1, 1), D(2004, 1, 1))
    assert whole == 2.0 and part1 + part2 == pytest.approx(2.0, abs=1e-15)


@pytest.mark.parametrize(
    "d1,d2,days",
    [
        (D(2025, 1, 31), D(2025, 2, 28), 28),  # D1=31 -> 30
        (D(2025, 1, 30), D(2025, 3, 31), 60),  # D2=31 -> 30 because D1 >= 30
        (D(2025, 1, 15), D(2025, 3, 31), 76),  # D2 stays 31 because D1 < 30
        (D(2024, 8, 31), D(2025, 2, 28), 178),
    ],
)
def test_thirty_360_bond_basis(d1, d2, days):
    assert get_day_counter(DayCount.THIRTY_360).day_count(d1, d2) == days
    assert year_fraction(DayCount.THIRTY_360, d1, d2) == days / 360


@pytest.mark.parametrize(
    "d1,d2,days", [(D(2025, 1, 15), D(2025, 3, 31), 75), (D(2025, 2, 28), D(2025, 3, 31), 32)]
)
def test_thirty_e_360(d1, d2, days):
    assert get_day_counter(DayCount.THIRTY_E_360).day_count(d1, d2) == days


def test_thirty_e_360_isda_month_end_and_termination_exception():
    dc = get_day_counter(DayCount.THIRTY_E_360_ISDA)
    assert dc.day_count(D(2025, 2, 28), D(2025, 3, 31)) == 30  # both month-ends -> 30
    assert dc.day_count(D(2024, 8, 31), D(2025, 2, 28)) == 180
    # last-of-February D2 that is the termination date is NOT moved to 30
    assert dc.day_count(D(2024, 8, 31), D(2025, 2, 28), termination=D(2025, 2, 28)) == 178


@pytest.mark.parametrize("dc", list(DayCount))
def test_zero_length_period_is_zero(dc):
    assert year_fraction(dc, D(2025, 5, 5), D(2025, 5, 5), D(2025, 1, 5), D(2025, 7, 5)) == 0.0


@pytest.mark.parametrize("dc", [DayCount.ACT_360, DayCount.ACT_365F, DayCount.ACT_ACT_ISDA, DayCount.ACT_ACT_ICMA])
def test_actual_conventions_are_antisymmetric(dc):
    a, b = D(2024, 2, 10), D(2025, 6, 1)
    assert year_fraction(dc, b, a, a, b) == pytest.approx(-year_fraction(dc, a, b, a, b), abs=1e-15)


def test_thirty_360_is_not_additive_counterexample():
    """Why the additivity invariant is only asserted for ACT conventions."""
    a, b, c = D(2025, 2, 28), D(2025, 3, 31), D(2025, 4, 30)
    dc = get_day_counter(DayCount.THIRTY_360)
    assert dc.day_count(a, b) + dc.day_count(b, c) == 33 + 30 != dc.day_count(a, c) == 62


def test_parsers_accept_aliases_and_reject_ambiguity():
    assert parse_day_count("Actual/Actual (ICMA)") is DayCount.ACT_ACT_ICMA
    assert parse_day_count("act/365 fixed") is DayCount.ACT_365F
    assert parse_day_count("30/360 Bond Basis") is DayCount.THIRTY_360
    assert parse_day_count(DayCount.ACT_360) is DayCount.ACT_360
    for ambiguous in ("ACT/ACT", "ACT/365", "nonsense"):
        with pytest.raises(UnsupportedConvention):
            parse_day_count(ambiguous)
    assert parse_bdc("mf").value == "MODIFIED_FOLLOWING"
    with pytest.raises(UnsupportedConvention):
        parse_bdc("sideways")
    assert parse_frequency("semiannual") == 2 and parse_frequency("4") == 4 and parse_frequency(12) == 12
    for bad in ("3", "2.5", "inf", "nan", "x"):
        with pytest.raises(UnsupportedConvention):
            parse_frequency(bad)
