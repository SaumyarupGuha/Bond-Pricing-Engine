"""Hypothesis strategies generating random but VALID term sheets.

Coverage: every day count, frequency, business-day convention and calendar;
short/long front stubs, back stubs, end-of-month rolls, ex-coupon windows,
amortization, calls, zero coupons, redemption premia, tenors up to 40 years.
"""

from __future__ import annotations

from datetime import date, timedelta

from hypothesis import assume, strategies as st

from bondengine.compiler import compile_bond
from bondengine.conventions import BusinessDayConvention, DayCount
from bondengine.dates import add_months, days_in_month, is_end_of_month
from bondengine.errors import BondEngineError
from bondengine.schedule import generate_schedule
from bondengine.termsheet import BondSpec

ALL_DC = list(DayCount)
ALL_BDC = list(BusinessDayConvention)
CALENDARS = ["NULL", "WEEKENDS", "IN"]


@st.composite
def bond_specs(
    draw,
    day_counts=ALL_DC,
    calendars=CALENDARS,
    bdcs=ALL_BDC,
    stubs: bool = True,
    eom: bool = True,
    extras: bool = True,
    max_day: int = 31,
    coupon: st.SearchStrategy | None = None,
):
    freq = draw(st.sampled_from([1, 2, 4, 12]))
    m = 12 // freq
    year = draw(st.integers(2005, 2045))
    month = draw(st.integers(1, 12))
    day = draw(st.integers(1, min(max_day, days_in_month(year, month))))
    maturity = date(year, month, day)
    use_eom = eom and draw(st.booleans()) if eom else False
    if use_eom and draw(st.booleans()):
        maturity = date(year, month, days_in_month(year, month))
    roll_eom = use_eom and is_end_of_month(maturity)
    n_regular = draw(st.integers(0, (40 * 12) // m if freq < 12 else 120))
    offset = draw(st.integers(0, 80)) if stubs else 0
    anchor = add_months(maturity, -(n_regular + 1) * m, eom=roll_eom)
    issue = anchor - timedelta(days=offset) if offset else anchor
    if offset and draw(st.booleans()):
        issue = anchor + timedelta(days=min(offset, 20))  # short stub inside a period
    assume(issue < maturity - timedelta(days=3))
    kwargs = dict(
        bond_id="P",
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=draw(coupon if coupon is not None else st.one_of(st.just(0.0), st.floats(0.0, 0.2))),
        frequency=freq,
        day_count=draw(st.sampled_from(day_counts)),
        business_day_convention=draw(st.sampled_from(bdcs)),
        calendar=draw(st.sampled_from(calendars)),
        end_of_month=use_eom,
    )
    if stubs:
        kind = draw(st.sampled_from(["none", "long_front", "back"]))
        if kind == "long_front" and n_regular >= 1 and offset:
            kwargs["first_coupon_date"] = add_months(maturity, -n_regular * m, eom=roll_eom)
        elif kind == "back" and n_regular >= 2:
            fwd_eom = use_eom and is_end_of_month(issue)
            k = draw(st.integers(1, n_regular))
            pen = add_months(issue, k * m, eom=fwd_eom)
            if issue < pen < maturity:
                kwargs["penultimate_coupon_date"] = pen
    if extras:
        kwargs["ex_coupon_days"] = draw(st.sampled_from([0, 0, 0, 1, 5, 10]))
        kwargs["redemption_pct"] = draw(st.sampled_from([100.0, 100.0, 100.0, 101.5]))
    try:
        spec = BondSpec(**kwargs)
        sched = generate_schedule(spec)
    except BondEngineError:
        assume(False)
    if extras and len(sched) > 2 and draw(st.booleans()):
        dates = [p.acc_end for p in sched[:-1]]
        kind = draw(st.sampled_from(["amort", "call"]))
        picks = draw(st.lists(st.sampled_from(dates), min_size=1, max_size=3, unique=True))
        if kind == "amort":
            spec = BondSpec(**{**kwargs, "amortization": tuple((d, 0.2) for d in picks)})
        else:
            spec = BondSpec(**{**kwargs, "call_schedule": tuple((d, 100.0 + 0.5 * i) for i, d in enumerate(picks))})
    return spec


@st.composite
def compiled_bonds(draw, **kwargs):
    """(spec, compiled bond) with a random settlement date inside the bond's life."""
    spec = draw(bond_specs(**kwargs))
    life = (spec.maturity_date - spec.issue_date).days
    settle = spec.issue_date + timedelta(days=draw(st.integers(0, life - 1)))
    try:
        cb = compile_bond(spec, settle)
    except BondEngineError:
        assume(False)
    return spec, cb


yields = st.floats(-0.02, 0.40, allow_nan=False)
