"""Exact numerical parity against QuantLib (an independent, industry-standard library).

Parity domain - chosen so both libraries implement the SAME convention:
* unadjusted payment dates (QuantLib discounts to adjusted payment dates; the
  street/ICMA convention we implement discounts on scheduled coupon dates);
* day of month <= 27 (avoids 30/360 month-end discounting differences, where
  QuantLib uses the day count between payment dates instead of whole periods);
* ex-coupon windows that do not reach back past the accrual start (QuantLib
  then reports zero accrued while still dropping the coupon).
Within that domain prices agree to ~1e-12 per 100 face.
"""

from datetime import date, timedelta

import QuantLib as ql
from hypothesis import assume, given, strategies as st

from bondengine import kernels as K
from bondengine.cashflows import build_cashflows
from bondengine.compiler import compile_bond
from bondengine.conventions import BusinessDayConvention, DayCount
from bondengine.daycount import year_fraction
from bondengine.errors import BondEngineError
from bondengine.schedule import generate_schedule
from tests.strategies import bond_specs

FREQ = {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly, 12: ql.Monthly}


def qd(d: date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def ql_dc(dc: DayCount, termination: date | None = None):
    return {
        DayCount.ACT_360: lambda: ql.Actual360(),
        DayCount.ACT_365F: lambda: ql.Actual365Fixed(),
        DayCount.ACT_ACT_ISDA: lambda: ql.ActualActual(ql.ActualActual.ISDA),
        DayCount.ACT_ACT_ICMA: lambda: ql.ActualActual(ql.ActualActual.ISMA),
        DayCount.THIRTY_360: lambda: ql.Thirty360(ql.Thirty360.BondBasis),
        DayCount.THIRTY_E_360: lambda: ql.Thirty360(ql.Thirty360.European),
        DayCount.THIRTY_E_360_ISDA: lambda: ql.Thirty360(ql.Thirty360.ISDA, qd(termination or date(2200, 1, 1))),
    }[dc]()


def ql_bond(spec):
    sch = ql.Schedule(
        qd(spec.issue_date), qd(spec.maturity_date), ql.Period(12 // spec.frequency, ql.Months), ql.NullCalendar(),
        ql.Unadjusted, ql.Unadjusted, ql.DateGeneration.Backward, False,
        qd(spec.first_coupon_date) if spec.first_coupon_date else ql.Date(),
        qd(spec.penultimate_coupon_date) if spec.penultimate_coupon_date else ql.Date(),
    )
    acc = ql_dc(spec.day_count, spec.maturity_date)
    bond = ql.FixedRateBond(
        0, 100.0, sch, [spec.coupon_rate], acc, ql.Unadjusted, 100.0, ql.Date(), ql.NullCalendar(),
        ql.Period(spec.ex_coupon_days, ql.Days), ql.NullCalendar(), ql.Unadjusted, False,
    )
    return sch, bond


parity_specs = bond_specs(
    calendars=["NULL"], bdcs=[BusinessDayConvention.UNADJUSTED], max_day=27, eom=False, extras=False,
    coupon=st.floats(0.0, 0.2),
).filter(
    # every schedule anchor <= 27th: month-end clamping then cannot make forward
    # (ours, from issue) and backward (QuantLib, from the penultimate date) differ
    lambda s: all(d is None or d.day <= 27 for d in (s.issue_date, s.first_coupon_date, s.penultimate_coupon_date))
)


@st.composite
def parity_cases(draw):
    spec = draw(parity_specs)
    ex = draw(st.sampled_from([0, 0, 3, 10]))
    if ex:
        from dataclasses import replace

        spec = replace(spec, ex_coupon_days=ex)
    life = (spec.maturity_date - spec.issue_date).days
    settle = spec.issue_date + timedelta(days=draw(st.integers(0, life - 1)))
    try:
        cb = compile_bond(spec, settle)
    except BondEngineError:
        assume(False)
    if cb.ex_coupon:
        assume(settle > cb.flows[0].period.acc_start)
    return spec, cb


@given(parity_specs)
def test_schedule_and_coupon_amounts_match(spec):
    sch, bond = ql_bond(spec)
    mine = [spec.issue_date] + [p.acc_end for p in generate_schedule(spec)]
    theirs = [date(d.year(), d.month(), d.dayOfMonth()) for d in sch]
    assert mine == theirs
    q_coupons = [c.amount() for c in bond.cashflows()][:-1]  # last one is the redemption
    my_coupons = [f.coupon for f in build_cashflows(spec)]
    assert len(q_coupons) == len(my_coupons)
    for a, b in zip(my_coupons, q_coupons):
        assert abs(a - b) <= 1e-12


@given(parity_cases(), st.floats(-0.01, 0.3))
def test_accrued_and_clean_price_match(case, y):
    spec, cb = case
    ql.Settings.instance().evaluationDate = qd(cb.settlement)
    _, bond = ql_bond(spec)
    ydc = ql_dc(spec.yield_day_count, spec.maturity_date)
    s = qd(cb.settlement)
    assert abs(cb.accrued - bond.accruedAmount(s)) <= 1e-12
    q_clean = bond.cleanPrice(y, ydc, ql.Compounded, FREQ[spec.frequency], s)
    my_clean = K.dirty_from_yield(cb.t, cb.cf, float(spec.frequency), y) - cb.accrued
    assert abs(my_clean - q_clean) <= 1e-11 * max(1.0, abs(q_clean))


@given(parity_cases(), st.floats(0.0, 0.25))
def test_yield_from_price_matches(case, y):
    spec, cb = case
    assume(cb.t[-1] > 0.02)  # sub-week bonds: yield is ill-conditioned for both libraries
    ql.Settings.instance().evaluationDate = qd(cb.settlement)
    _, bond = ql_bond(spec)
    ydc = ql_dc(spec.yield_day_count, spec.maturity_date)
    f = float(spec.frequency)
    clean = K.dirty_from_yield(cb.t, cb.cf, f, y) - cb.accrued
    q_y = bond.bondYield(ql.BondPrice(clean, ql.BondPrice.Clean), ydc, ql.Compounded, FREQ[spec.frequency],
                         qd(cb.settlement), 1e-14, 500)
    my_y, _, status = K.solve_yield(cb.t, cb.cf, f, clean + cb.accrued, 0.05)
    assert status == K.STATUS_OK
    assert abs(my_y - q_y) <= 1e-9


@given(st.dates(date(1995, 1, 1), date(2070, 1, 1)), st.integers(0, 3000), st.sampled_from(list(DayCount)))
def test_day_counts_match_on_random_dates(d1, n, dc):
    d2 = d1 + timedelta(days=n)
    if dc is DayCount.ACT_ACT_ICMA:
        ref_s, ref_e = d1, d1 + timedelta(days=182) if n < 182 else d2
        mine = year_fraction(dc, d1, d2, ref_s, ref_e)
        theirs = ql_dc(dc).yearFraction(qd(d1), qd(d2), qd(ref_s), qd(ref_e))
    else:
        mine = year_fraction(dc, d1, d2, termination=d2)
        theirs = ql_dc(dc, d2).yearFraction(qd(d1), qd(d2))
    assert abs(mine - theirs) <= 1e-14
