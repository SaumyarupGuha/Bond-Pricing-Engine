"""Core system invariants, proven on randomly generated (out-of-sample) bonds.

I1  dirty == clean + accrued
I2  price is strictly decreasing and convex in yield
I3  yield == coupon, settled on a coupon date  ->  clean == 100 (par)
I4  yield(price(y)) == y
I5  sum of discounted cash flows == dirty price (independent recomputation)
I6  -coupon <= accrued <= coupon; negative exactly inside the ex-coupon window
I7  schedules are contiguous, ordered, start at issue and end at maturity
I8  year fractions: yf(d,d)=0; additive for ACT conventions
I9  0 < Macaulay duration <= final cash-flow time; == it for zero coupons
I10 analytic DV01/convexity == finite differences
I11 compiled batch kernel == pure-Python reference (bitwise)
I14 Z-spread of a bond priced off the curve with zero spread == 0
plus: YTW <= YTM, price-to-worst <= price, higher coupon => higher price
"""

import math
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
from hypothesis import assume, given, strategies as st

from bondengine import baselines, kernels as K
from bondengine.analytics import analytics_from_yield, price_to_worst
from bondengine.cashflows import build_cashflows
from bondengine.compiler import build_store, compile_bond
from bondengine.conventions import DayCount
from bondengine.curves import CurveInstrument as CI
from bondengine.curves import bootstrap
from bondengine.daycount import year_fraction
from bondengine.errors import BondEngineError
from bondengine.schedule import generate_schedule
from bondengine.spreads import curve_dirty, z_spread
from tests.strategies import bond_specs, compiled_bonds, yields


def _f(cb) -> float:
    return float(cb.frequency)


@given(compiled_bonds(), yields)
def test_i1_dirty_equals_clean_plus_accrued(case, y):
    _, cb = case
    a = analytics_from_yield(cb, y)
    assert abs(a.dirty - (a.clean + a.accrued)) <= 1e-12 * max(1.0, a.dirty)


@given(compiled_bonds(), st.floats(-0.015, 0.35), st.floats(1e-4, 0.05), st.floats(1e-4, 0.05))
def test_i2_price_strictly_decreasing_and_convex(case, y1, d1, d2):
    _, cb = case
    assume(cb.t[-1] > 1e-3)
    y2, y3 = y1 + d1, y1 + d1 + d2
    p1, p2, p3 = (K.dirty_from_yield(cb.t, cb.cf, _f(cb), y) for y in (y1, y2, y3))
    assert p1 > p2 > p3 > 0
    chord = (d2 * p1 + d1 * p3) / (d1 + d2)  # convexity: the curve lies below its chords
    assert p2 <= chord * (1 + 1e-12)


@given(bond_specs(day_counts=[DayCount.ACT_ACT_ICMA, DayCount.THIRTY_360], max_day=28, eom=False, extras=False,
                  coupon=st.floats(0.0, 0.2)), st.data())
def test_i3_par_bond_prices_at_par_on_coupon_dates(spec, data):
    assume(spec.penultimate_coupon_date is None)  # a back stub is not a full period
    coupon_dates = [p.acc_end for p in generate_schedule(spec)[:-1] if p.acc_end > spec.issue_date]
    assume(coupon_dates)
    settle = data.draw(st.sampled_from(coupon_dates))
    cb = compile_bond(spec, settle)
    assume(all(f.period.regular for f in cb.flows))
    a = analytics_from_yield(cb, spec.coupon_rate)
    assert abs(a.clean - 100.0) < 1e-9


@given(compiled_bonds(), yields)
def test_i4_yield_price_round_trip(case, y):
    _, cb = case
    f = _f(cb)
    target = K.dirty_from_yield(cb.t, cb.cf, f, y)
    ys, iters, status = K.solve_yield(cb.t, cb.cf, f, target, cb.spec.coupon_rate)
    assert status == K.STATUS_OK and iters <= 60
    _, mod, *_ = K.risk_from_yield(cb.t, cb.cf, f, y)
    # yield precision is limited by price precision / price sensitivity (conditioning)
    assert abs(ys - y) <= 1e-13 + 2e-12 / max(mod, 1e-6)
    assert abs(K.dirty_from_yield(cb.t, cb.cf, f, ys) - target) <= 1e-11 * target


@given(compiled_bonds(), yields)
def test_i5_sum_of_discounted_cashflows(case, y):
    _, cb = case
    f = _f(cb)
    pv = math.fsum(c * (1 + y / f) ** (-t) for t, c in zip(cb.t, cb.cf))  # independent formula
    assert abs(K.dirty_from_yield(cb.t, cb.cf, f, y) - pv) <= 1e-11 * max(pv, 1.0)


@given(compiled_bonds())
def test_i6_accrued_bounds(case):
    spec, cb = case
    flow = cb.flows[0]
    coupon_per100_out = flow.coupon * 100.0 / cb.outstanding
    assert -coupon_per100_out - 1e-9 <= cb.accrued <= coupon_per100_out + 1e-9
    if cb.ex_coupon:
        assert cb.accrued <= 0.0 and cb.cf[0] == flow.principal * 100.0 / cb.outstanding
    else:
        assert cb.accrued >= 0.0


@given(bond_specs())
def test_i7_schedule_structure(spec):
    periods = generate_schedule(spec)
    assert periods[0].acc_start == spec.issue_date and periods[-1].acc_end == spec.maturity_date
    for a, b in zip(periods, periods[1:]):
        assert a.acc_end == b.acc_start  # contiguous, no gaps or overlaps
        assert a.pay_date < b.pay_date
    for p in periods:
        assert p.acc_start < p.acc_end and p.ref_start < p.ref_end
        if p.regular:
            assert (p.ref_start, p.ref_end) == (p.acc_start, p.acc_end)
            if spec.day_count is DayCount.ACT_ACT_ICMA:
                yf = year_fraction(DayCount.ACT_ACT_ICMA, p.acc_start, p.acc_end, p.ref_start, p.ref_end)
                assert abs(yf - 1.0 / spec.frequency) < 1e-15
    flows = build_cashflows(spec)
    expected_principal = 100.0 * (1 - sum(x for _, x in spec.amortization)) * spec.redemption_pct / 100.0
    expected_principal += 100.0 * sum(x for _, x in spec.amortization)
    assert abs(sum(f.principal for f in flows) - expected_principal) < 1e-9  # principal conserved


@given(st.dates(date(1990, 1, 1), date(2080, 1, 1)), st.integers(0, 4000), st.integers(0, 4000))
def test_i8_year_fraction_identities(d, n1, n2):
    a, b, c = d, d + timedelta(days=n1), d + timedelta(days=n1 + n2)
    for dc in DayCount:
        assert year_fraction(dc, a, a, a, a + timedelta(days=180)) == 0.0
    for dc in (DayCount.ACT_360, DayCount.ACT_365F, DayCount.ACT_ACT_ISDA):
        assert abs(year_fraction(dc, a, b) + year_fraction(dc, b, c) - year_fraction(dc, a, c)) < 1e-12


@given(compiled_bonds(), yields)
def test_i9_duration_bounds(case, y):
    spec, cb = case
    _, mod, mac, cvx, _ = K.risk_from_yield(cb.t, cb.cf, _f(cb), y)
    t_last = cb.t[-1] / spec.frequency
    assert 0.0 <= mac <= t_last * (1 + 1e-12) and cvx > 0
    if len(cb.t) == 1:
        assert abs(mac - t_last) <= 1e-12 * max(1.0, t_last)


@given(compiled_bonds(), st.floats(0.0, 0.3))
def test_i10_analytic_risk_equals_finite_differences(case, y):
    _, cb = case
    assume(cb.t[-1] > 0.05)
    f, h = _f(cb), 1e-5
    p, mod, _, cvx, dv01 = K.risk_from_yield(cb.t, cb.cf, f, y)
    up, dn = K.dirty_from_yield(cb.t, cb.cf, f, y + h), K.dirty_from_yield(cb.t, cb.cf, f, y - h)
    assert abs(dv01 - (dn - up) / (2 * h) * 1e-4) <= 1e-6 * max(dv01, 1e-8) + 1e-12
    assert abs(cvx - (up + dn - 2 * p) / (h * h) / p) <= 2e-3 * cvx + 1e-3


@given(st.lists(compiled_bonds(), min_size=1, max_size=8), st.lists(yields, min_size=8, max_size=8))
def test_i11_batch_kernel_equals_reference_bitwise(cases, ys):
    store = build_store([cb for _, cb in cases])
    y = np.array(ys[: store.size])
    idx = np.arange(store.size, dtype=np.int64)
    fast = K.batch_dirty_from_yield(store.offsets, store.t, store.cf, store.freq, idx, y)
    ref = baselines.py_batch_dirty(store.offsets, store.t, store.cf, store.freq, y)
    assert np.array_equal(fast, np.array(ref), equal_nan=True)


_CURVE = bootstrap("P", date(2026, 12, 4), [CI("par", 0.5, 0.055), CI("par", 2, 0.059), CI("par", 5, 0.0638),
                                             CI("par", 10, 0.0668), CI("par", 30, 0.0712)])


@given(bond_specs(), st.floats(-0.01, 0.08))
def test_i14_zspread_recovers_the_spread_used_to_price(spec, z_true):
    settle = date(2026, 12, 7)
    assume(spec.issue_date <= settle < spec.maturity_date)
    try:
        cb = compile_bond(spec, settle)
    except BondEngineError:
        assume(False)
    assume(cb.tau[-1] > 0.01)
    p0 = curve_dirty(cb, _CURVE, 0.0)
    assert abs(z_spread(cb, _CURVE, p0)) < 1e-10
    p = curve_dirty(cb, _CURVE, z_true)
    assert abs(z_spread(cb, _CURVE, p) - z_true) < 1e-10


@given(compiled_bonds(), yields)
def test_worst_case_measures(case, y):
    _, cb = case
    a = analytics_from_yield(cb, y)
    assert a.ytw <= a.ytm
    assert price_to_worst(cb, y)[0] <= a.dirty + 1e-12


@given(bond_specs(extras=False), st.floats(0.0, 0.15), st.floats(0.001, 0.05), yields)
def test_higher_coupon_means_higher_price(spec, c, dc, y):
    lo = replace(spec, coupon_rate=c)
    hi = replace(spec, coupon_rate=c + dc)
    settle = spec.issue_date + (spec.maturity_date - spec.issue_date) // 2
    cl, ch = compile_bond(lo, settle), compile_bond(hi, settle)
    assert K.dirty_from_yield(ch.t, ch.cf, _f(ch), y) > K.dirty_from_yield(cl.t, cl.cf, _f(cl), y)
