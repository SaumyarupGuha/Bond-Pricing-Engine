"""Hand-picked boundary cases, each with an independently derived expected value.

Property tests explore the space at random; these pin down the corners where
bond engines classically break: leap days, month ends, settlement exactly on a
coupon / issue / ex-date, the last day before maturity, very long schedules,
zero coupons, absurd yields and holiday rolls.
"""

from datetime import date, timedelta

import math
import pytest

from bondengine import kernels as K
from bondengine.analytics import analytics_from_clean, analytics_from_yield
from bondengine.calendar import get_calendar
from bondengine.compiler import compile_bond, settlement_date
from bondengine.conventions import BusinessDayConvention as BDC
from bondengine.conventions import DayCount
from bondengine.daycount import year_fraction
from bondengine.errors import SettlementError
from bondengine.schedule import generate_schedule
from bondengine.termsheet import BondSpec


def bond(**kw) -> BondSpec:
    base = dict(bond_id="E", issue_date=date(2024, 1, 15), maturity_date=date(2030, 1, 15), coupon_rate=0.07,
                frequency=2, day_count=DayCount.ACT_ACT_ICMA, calendar="NULL",
                business_day_convention=BDC.UNADJUSTED)
    base.update(kw)
    return BondSpec(**base)


def dirty(cb, y):
    return float(K.dirty_from_yield(cb.t, cb.cf, float(cb.frequency), y))


# ---------------------------------------------------------------- settlement position
def test_settlement_on_a_coupon_date_has_zero_accrued_and_a_whole_first_period():
    cb = compile_bond(bond(), date(2026, 7, 15))
    assert cb.accrued == 0.0 and cb.t[0] == 1.0 and len(cb.t) == 7
    assert abs(analytics_from_yield(cb, 0.07).clean - 100.0) < 1e-12  # par bond at par


def test_settlement_on_issue_date():
    cb = compile_bond(bond(), date(2024, 1, 15))
    assert cb.accrued == 0.0 and len(cb.t) == 12 and cb.t[0] == 1.0


def test_one_day_before_maturity():
    spec = bond()
    cb = compile_bond(spec, date(2030, 1, 14))
    assert len(cb.t) == 1 and cb.cf[0] == pytest.approx(103.5, abs=1e-12)
    assert cb.t[0] == pytest.approx(1 / 184, abs=1e-15)  # 1 day of a 184-day period, in periods
    assert cb.accrued == pytest.approx(3.5 * 183 / 184, abs=1e-12)
    a = analytics_from_clean(cb, 100.0)
    assert math.isfinite(a.ytm) and a.macaulay_duration == pytest.approx(1 / 368, rel=1e-12)


def test_settlement_on_or_after_maturity_is_a_typed_error():
    for s in (date(2030, 1, 15), date(2031, 1, 1)):
        with pytest.raises(SettlementError):
            compile_bond(bond(), s)
    with pytest.raises(SettlementError):
        compile_bond(bond(), date(2023, 1, 1))  # before issue


def test_settlement_lag_skips_weekends_and_holidays():
    assert settlement_date(bond(calendar="WEEKENDS"), date(2026, 12, 4)) == date(2026, 12, 7)  # Fri -> Mon
    assert settlement_date(bond(calendar="IN"), date(2027, 1, 25)) == date(2027, 1, 27)  # skips Republic Day
    assert settlement_date(bond(calendar="WEEKENDS", settlement_lag=0), date(2026, 12, 5)) == date(2026, 12, 7)
    assert settlement_date(bond(calendar="WEEKENDS", settlement_lag=2), date(2026, 12, 3)) == date(2026, 12, 7)


# ---------------------------------------------------------------- leap years and month ends
def test_leap_year_day_counts():
    assert year_fraction(DayCount.ACT_ACT_ISDA, date(2023, 12, 1), date(2024, 3, 1)) == 31 / 365 + 60 / 366
    assert year_fraction(DayCount.ACT_ACT_ISDA, date(2024, 1, 1), date(2025, 1, 1)) == 1.0
    assert year_fraction(DayCount.ACT_365F, date(2024, 1, 1), date(2025, 1, 1)) == 366 / 365
    assert year_fraction(DayCount.THIRTY_360, date(2024, 2, 29), date(2024, 3, 31)) == 32 / 360
    assert year_fraction(DayCount.THIRTY_E_360, date(2024, 2, 29), date(2024, 3, 31)) == 31 / 360
    # 30E/360 ISDA: Feb month-end counts as the 30th, except at termination
    assert year_fraction(DayCount.THIRTY_E_360_ISDA, date(2023, 8, 31), date(2024, 2, 29)) == 0.5
    assert year_fraction(DayCount.THIRTY_E_360_ISDA, date(2023, 8, 31), date(2024, 2, 29),
                         termination=date(2024, 2, 29)) == 179 / 360


def test_accrued_across_feb_29():
    spec = bond(issue_date=date(2024, 1, 10), maturity_date=date(2029, 1, 10), frequency=1, coupon_rate=0.05,
                day_count=DayCount.ACT_365F)
    cb = compile_bond(spec, date(2024, 3, 1))
    assert cb.accrued == pytest.approx(5.0 * 51 / 365, abs=1e-12)  # Jan 10 -> Mar 1 2024 = 51 days


def test_end_of_month_schedule_tracks_month_ends():
    common = dict(issue_date=date(2025, 2, 28), maturity_date=date(2028, 2, 29), coupon_rate=0.06)
    eom = [p.acc_end for p in generate_schedule(bond(end_of_month=True, **common))]
    assert eom == [date(2025, 8, 31), date(2026, 2, 28), date(2026, 8, 31), date(2027, 2, 28), date(2027, 8, 31),
                   date(2028, 2, 29)]
    plain = [p.acc_end for p in generate_schedule(bond(**common))]
    assert plain[0] == date(2025, 8, 29) and plain[-2] == date(2027, 8, 29)  # clamped from the 29th, no drift
    cb = compile_bond(bond(end_of_month=True, **common), date(2025, 2, 28))
    assert all(p.regular for p in (f.period for f in cb.flows))
    assert abs(analytics_from_yield(cb, 0.06).clean - 100.0) < 1e-12


# ---------------------------------------------------------------- business days
def test_holiday_moves_payment_but_not_discounting():
    spec_in = bond(issue_date=date(2025, 2, 15), maturity_date=date(2030, 8, 15), calendar="IN",
                   business_day_convention=BDC.FOLLOWING)
    pays = {p.acc_end: p.pay_date for p in generate_schedule(spec_in)}
    assert pays[date(2028, 8, 15)] == date(2028, 8, 16)  # Independence Day (a Tuesday)
    assert pays[date(2026, 8, 15)] == date(2026, 8, 17)  # Saturday -> Monday
    null = compile_bond(bond(issue_date=date(2025, 2, 15), maturity_date=date(2030, 8, 15)), date(2026, 12, 7))
    adj = compile_bond(spec_in, date(2026, 12, 7))
    assert list(adj.t) == list(null.t) and list(adj.cf) == list(null.cf)  # street convention: unadjusted dates
    j = [f.period.acc_end for f in adj.flows].index(date(2028, 8, 15))
    assert adj.tau[j] - null.tau[j] == pytest.approx(1 / 365, abs=1e-15)  # curve discounting uses cash dates


def test_modified_following_stays_in_month():
    cal = get_calendar("WEEKENDS")
    assert cal.adjust(date(2027, 7, 31), BDC.FOLLOWING) == date(2027, 8, 2)
    assert cal.adjust(date(2027, 7, 31), BDC.MODIFIED_FOLLOWING) == date(2027, 7, 30)
    assert cal.adjust(date(2027, 5, 1), BDC.MODIFIED_PRECEDING) == date(2027, 5, 3)


def test_preceding_maturity_on_a_saturday():
    spec = bond(issue_date=date(2023, 1, 15), maturity_date=date(2028, 1, 15), calendar="WEEKENDS",
                business_day_convention=BDC.PRECEDING)
    assert generate_schedule(spec)[-1].pay_date == date(2028, 1, 14)
    cb = compile_bond(spec, date(2028, 1, 13))
    assert len(cb.t) == 1
    with pytest.raises(SettlementError):  # final cash already paid on Friday
        compile_bond(spec, date(2028, 1, 14))


# ---------------------------------------------------------------- ex-coupon window boundaries
def test_ex_coupon_boundary_is_inclusive():
    spec = bond(ex_coupon_days=7)
    cum = compile_bond(spec, date(2027, 1, 7))  # 8 days before the 15th
    ex = compile_bond(spec, date(2027, 1, 8))  # exactly 7 days before
    assert not cum.ex_coupon and cum.accrued > 0 and cum.cf[0] == pytest.approx(3.5)
    assert ex.ex_coupon and ex.cf[0] == 0.0
    assert ex.accrued == pytest.approx(-3.5 * 7 / 184, abs=1e-12)  # buyer pays back 7 days
    # dirty prices differ by (almost exactly) the PV of the coupon the buyer lost
    y = 0.07
    lost = 3.5 * (1 + y / 2) ** (-ex.t[0])
    assert dirty(cum, y) - dirty(ex, y) == pytest.approx(lost, abs=0.02)


# ---------------------------------------------------------------- shapes
def test_single_period_bond():
    spec = bond(issue_date=date(2026, 6, 15), maturity_date=date(2027, 6, 15), frequency=1)
    cb = compile_bond(spec, date(2026, 12, 15))
    assert len(cb.t) == 1 and cb.cf[0] == pytest.approx(107.0, abs=1e-12)
    a = analytics_from_yield(cb, 0.07)
    assert a.dirty == pytest.approx(107.0 / 1.07 ** cb.t[0], rel=1e-14)


def test_zero_coupon_bond():
    spec = bond(coupon_rate=0.0)
    cb = compile_bond(spec, date(2026, 12, 7))
    assert cb.accrued == 0.0 and cb.cf[-1] == 100.0 and not any(cb.cf[:-1])
    a = analytics_from_yield(cb, 0.08)
    assert a.macaulay_duration == pytest.approx(cb.t[-1] / 2, rel=1e-14)
    assert a.dirty == pytest.approx(100.0 * 1.04 ** (-cb.t[-1]), rel=1e-14)


def test_forty_year_monthly_bond():
    spec = bond(issue_date=date(2026, 12, 15), maturity_date=date(2066, 12, 15), frequency=12, coupon_rate=0.072)
    cb = compile_bond(spec, date(2026, 12, 15))
    assert len(cb.t) == 480 and cb.t[-1] == 480.0
    a = analytics_from_yield(cb, 0.072)
    assert abs(a.clean - 100.0) < 1e-10
    y = analytics_from_clean(cb, 97.25).ytm
    r = y / 12  # independent closed form: level annuity + discounted redemption
    annuity = 0.6 * (1 - (1 + r) ** -480) / r + 100 * (1 + r) ** -480
    assert annuity == pytest.approx(97.25, abs=1e-9)


def test_amortizer_prices_per_100_outstanding():
    spec = bond(amortization=((date(2027, 1, 15), 0.25), (date(2028, 1, 15), 0.25)))
    cb = compile_bond(spec, date(2028, 1, 15))  # half the face already repaid
    assert cb.outstanding == pytest.approx(50.0)
    assert abs(analytics_from_yield(cb, 0.07).clean - 100.0) < 1e-12


def test_past_call_dates_drop_out_of_the_workouts():
    spec = bond(call_schedule=((date(2026, 1, 15), 102.0), (date(2028, 1, 15), 101.0)))
    cb = compile_bond(spec, date(2026, 12, 7))
    assert [w.redemption_date for w in cb.calls] == [date(2028, 1, 15)]


# ---------------------------------------------------------------- extreme yields and prices
@pytest.mark.parametrize("y", [-0.9, -0.5, -0.02, 0.0, 1e-12, 0.5, 2.0, 25.0])
def test_extreme_yields_round_trip(y):
    cb = compile_bond(bond(), date(2026, 12, 7))
    p = dirty(cb, y)
    assert math.isfinite(p) and p > 0
    ys, _, status = K.solve_yield(cb.t, cb.cf, 2.0, p, 0.07)
    assert status == K.STATUS_OK and ys == pytest.approx(y, rel=1e-9, abs=1e-12)


def test_unattainable_or_invalid_targets_are_flagged_not_crashed():
    cb = compile_bond(bond(maturity_date=date(2027, 1, 15)), date(2026, 12, 7))
    f = 2.0
    for bad in (0.0, -5.0, math.nan, math.inf):
        assert K.solve_yield(cb.t, cb.cf, f, bad, 0.07)[2] == K.STATUS_BAD_INPUT
    assert K.solve_yield(cb.t, cb.cf, f, 1e300, 0.07)[2] == K.STATUS_NO_BRACKET  # needs yield < -100%
    y, _, status = K.solve_yield(cb.t, cb.cf, f, 1e-6, 0.07)  # absurdly cheap: huge but finite yield
    assert status in (K.STATUS_OK, K.STATUS_NO_BRACKET) and (status != K.STATUS_OK or y > 10)


def test_nan_yield_propagates_as_nan_price():
    cb = compile_bond(bond(), date(2026, 12, 7))
    assert math.isnan(dirty(cb, math.nan))


def test_timedelta_sanity_for_dates_far_out():
    spec = bond(issue_date=date(2060, 1, 15), maturity_date=date(2099, 1, 15), frequency=1)
    cb = compile_bond(spec, date(2060, 1, 15) + timedelta(days=1))
    assert len(cb.t) == 39 and math.isfinite(dirty(cb, 0.05))
