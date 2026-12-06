"""Analytics API, yield-to-worst, curves, spreads and key-rate durations."""

import math
from datetime import date

import numpy as np
import pytest

from bondengine.analytics import (
    analytics_from_clean,
    analytics_from_yield,
    clean_from_yield,
    price_to_worst,
    yield_from_clean,
    yield_to_worst,
)
from bondengine.compiler import compile_bond
from bondengine.conventions import DayCount
from bondengine.curves import CurveInstrument as CI
from bondengine.curves import DiscountCurve, bootstrap
from bondengine.errors import CurveError, SolverError
from bondengine.spreads import curve_dirty, effective_duration, g_spread, key_rate_durations, z_spread
from bondengine.termsheet import BondSpec

D = date
REF = D(2026, 12, 4)


def spec(**kw) -> BondSpec:
    base = dict(bond_id="A", issue_date=D(2024, 3, 15), maturity_date=D(2034, 3, 15), coupon_rate=0.075,
                frequency=2, day_count=DayCount.THIRTY_360, calendar="NULL")
    base.update(kw)
    return BondSpec(**base)


@pytest.fixture(scope="module")
def curve():
    return bootstrap("G", REF, [CI("par", 0.25, 0.055), CI("par", 1, 0.0574), CI("par", 2, 0.059),
                                CI("par", 5, 0.0638), CI("par", 10, 0.0668), CI("par", 30, 0.0712)])


def test_analytics_consistency():
    cb = compile_bond(spec(), D(2026, 12, 7))
    a = analytics_from_clean(cb, 101.25)
    assert a.clean == pytest.approx(101.25, abs=1e-10)
    assert a.dirty == pytest.approx(a.clean + a.accrued, abs=1e-12)
    assert a.yield_elasticity == pytest.approx(-a.modified_duration * a.ytm)
    assert a.ytw == a.ytm and a.ytw_date == D(2034, 3, 15)
    assert yield_from_clean(cb, clean_from_yield(cb, 0.0712)) == pytest.approx(0.0712, abs=1e-13)
    assert a.to_dict()["settlement"] == "2026-12-07"
    with pytest.raises(SolverError):
        analytics_from_clean(cb, -cb.accrued - 1.0)  # dirty price below zero


def test_yield_to_worst_for_premium_callable():
    s = spec(coupon_rate=0.10, call_schedule=((D(2027, 9, 15), 100.0), (D(2029, 3, 15), 100.0)))
    cb = compile_bond(s, D(2026, 12, 7))
    a = analytics_from_yield(cb, 0.05)  # deep premium: the issuer would call early
    assert a.ytw < a.ytm and a.ytw_date == D(2027, 9, 15)
    p_worst, d_worst = price_to_worst(cb, 0.05)
    assert p_worst < a.dirty and d_worst == D(2027, 9, 15)
    discount = analytics_from_yield(cb, 0.15)  # deep discount: no call is worse than maturity
    assert discount.ytw == discount.ytm
    assert yield_to_worst(cb, discount.dirty)[1] == s.maturity_date


def test_bootstrap_reprices_inputs_exactly(curve):
    assert max(abs(e) for e in curve.reprice_errors()) < 1e-13
    z = bootstrap("Z", REF, [CI("zero", 1, 0.05), CI("zero", 5, 0.06)])
    assert z.zero_rate(5.0) == pytest.approx(0.06, abs=1e-15)
    assert z.zero_rate(0.0) == pytest.approx(0.05) and z.discount(0.0) == 1.0
    assert max(abs(e) for e in z.reprice_errors()) < 1e-15
    mixed = bootstrap("M", REF, [CI("zero", 0.5, 0.05), CI("par", 3, 0.06, 1), CI("par", 0.1, 0.049, 12)])
    assert max(abs(e) for e in mixed.reprice_errors()) < 1e-13


def test_curve_validation():
    for bad in (dict(kind="swap"), dict(tenor=0.0), dict(tenor=float("nan")), dict(rate=2.0), dict(frequency=3)):
        args = {"kind": "par", "tenor": 1.0, "rate": 0.05, "frequency": 2, **bad}
        with pytest.raises(CurveError):
            CI(**args)
    with pytest.raises(CurveError, match="no instruments"):
        bootstrap("E", REF, [])
    with pytest.raises(CurveError, match="duplicate"):
        bootstrap("E", REF, [CI("par", 1, 0.05), CI("zero", 1, 0.05)])
    with pytest.raises(CurveError):
        DiscountCurve("X", REF, np.array([2.0, 1.0]), np.array([-0.1, -0.05]))
    with pytest.raises(CurveError):
        DiscountCurve("X", REF, np.array([1.0]), np.array([np.nan]))


def test_bumps(curve):
    up = curve.bumped(1.0)
    for t in curve.node_t:
        assert up.zero_rate(t) - curve.zero_rate(t) == pytest.approx(1e-4, abs=1e-12)
    one = curve.bumped(1.0, node=2)
    assert one.zero_rate(curve.node_t[2]) - curve.zero_rate(curve.node_t[2]) == pytest.approx(1e-4, abs=1e-12)
    assert one.zero_rate(curve.node_t[4]) == curve.zero_rate(curve.node_t[4])
    assert curve.time(D(2027, 12, 4)) == 365 / 365


def test_zspread_and_gspread(curve):
    cb = compile_bond(spec(curve_id="G"), D(2026, 12, 7))
    p0 = curve_dirty(cb, curve, 0.0)
    assert abs(z_spread(cb, curve, p0)) < 1e-13  # a bond priced off the curve has zero spread
    p = curve_dirty(cb, curve, 0.0150)
    assert z_spread(cb, curve, p) == pytest.approx(0.0150, abs=1e-13)
    a = analytics_from_clean(cb, p - cb.accrued)
    assert g_spread(cb, curve, a.ytm) > 0.01
    with pytest.raises(SolverError):
        z_spread(cb, curve, -1.0)


def test_key_rate_durations_sum_to_effective_duration(curve):
    cb = compile_bond(spec(), D(2026, 12, 7))
    krd = key_rate_durations(cb, curve, 0.003)
    eff = effective_duration(cb, curve, 0.003)
    assert krd.sum() == pytest.approx(eff, rel=1e-6)
    assert krd[-1] < krd[-2]  # a 2034 bond has little 30y risk
    assert np.all(krd >= -1e-12)
    a = analytics_from_clean(cb, curve_dirty(cb, curve, 0.003) - cb.accrued)
    assert eff == pytest.approx(a.modified_duration, rel=0.05)  # same order as yield duration
    assert not math.isnan(eff)


def test_brent_root_finder():
    from bondengine.numerics import brent

    root = brent(lambda x: x**3 - 2 * x - 5, 2.0, 3.0)
    assert abs(root**3 - 2 * root - 5) < 1e-12
    assert brent(lambda x: x - 1.0, 1.0, 2.0) == 1.0 and brent(lambda x: x - 2.0, 1.0, 2.0) == 2.0
    with pytest.raises(ValueError, match="bracketed"):
        brent(lambda x: x * x + 1, -1.0, 1.0)
    with pytest.raises(ValueError, match="finite"):
        brent(lambda x: math.inf, 0.0, 1.0)
