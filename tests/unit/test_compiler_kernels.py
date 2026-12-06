"""Compile phase (accrued, exponents, ex-coupon, calls, cache, CSR) and kernels."""

import math
from datetime import date

import numpy as np
import pytest

from bondengine import baselines, kernels as K
from bondengine.compiler import CompileCache, build_store, compile_bond, compile_universe, settlement_date
from bondengine.conventions import DayCount
from bondengine.errors import SettlementError
from bondengine.termsheet import BondSpec

D = date


def spec(**kw) -> BondSpec:
    base = dict(bond_id="C", issue_date=D(2024, 1, 15), maturity_date=D(2030, 1, 15), coupon_rate=0.07,
                frequency=2, day_count=DayCount.ACT_ACT_ICMA, calendar="NULL")
    base.update(kw)
    return BondSpec(**base)


# ---------------------------------------------------------------- compile
def test_accrued_and_discount_exponents():
    cb = compile_bond(spec(), D(2025, 5, 3))
    # 108 of 181 days of the Jan-15 -> Jul-15 period have elapsed
    assert cb.accrued == pytest.approx(100 * 0.07 * 0.5 * 108 / 181, abs=1e-12)
    assert cb.t[0] == pytest.approx(73 / 181, abs=1e-15)  # fraction of the period left
    assert np.allclose(np.diff(cb.t), 1.0, atol=1e-12, rtol=0)  # +1 per regular period
    assert cb.previous_coupon_date == D(2025, 1, 15) and cb.next_coupon_date == D(2025, 7, 15)
    assert cb.tau[0] == (D(2025, 7, 15) - D(2025, 5, 3)).days / 365


def test_first_period_fraction_is_e_minus_a_for_thirty_360():
    """Regression vs QuantLib: 30/360 is not additive around the 31st.
    Period 2003-01-04 -> 2004-01-04 (E = 360 days); settlement 2003-10-31:
    A = 297 days, so the remaining fraction is 63/360 (not the direct count 64)."""
    s = spec(issue_date=D(1997, 1, 4), maturity_date=D(2005, 1, 4), frequency=1, coupon_rate=0.0,
             day_count=DayCount.THIRTY_360)
    cb = compile_bond(s, D(2003, 10, 31))
    assert cb.t[0] == pytest.approx(63 / 360, abs=1e-15) and cb.t[1] == pytest.approx(1 + 63 / 360, abs=1e-15)


def test_settlement_on_coupon_date_has_zero_accrued():
    cb = compile_bond(spec(), D(2025, 7, 15))
    assert cb.accrued == 0.0 and cb.t[0] == 1.0 and len(cb.t) == 9


def test_ex_coupon_window():
    s = spec(ex_coupon_days=10)
    before = compile_bond(s, D(2025, 7, 4))
    inside = compile_bond(s, D(2025, 7, 8))
    assert not before.ex_coupon and before.accrued > 0
    assert inside.ex_coupon
    assert inside.accrued == pytest.approx(-100 * 0.07 * 0.5 * 7 / 181, abs=1e-12)
    assert inside.cf[0] == 0.0  # the buyer will not receive this coupon
    assert before.cf[0] == pytest.approx(3.5)


def test_settlement_bounds():
    with pytest.raises(SettlementError, match="before issue"):
        compile_bond(spec(), D(2023, 12, 31))
    with pytest.raises(SettlementError, match="matured"):
        compile_bond(spec(), D(2030, 1, 15))
    assert compile_bond(spec(), D(2024, 1, 15)).accrued == 0.0  # settle on issue date
    assert compile_bond(spec(), D(2030, 1, 14)).t.size == 1  # one day before maturity


def test_amortizing_bond_quoted_per_100_outstanding():
    s = spec(amortization=((D(2025, 1, 15), 0.5),))
    cb = compile_bond(s, D(2025, 3, 1))
    assert cb.outstanding == 50.0
    assert cb.cf[-1] == pytest.approx(103.5)  # 50 outstanding -> scaled to per 100 outstanding


def test_call_workouts():
    s = spec(call_schedule=((D(2027, 1, 15), 101.0), (D(2024, 7, 15), 102.0)))
    cb = compile_bond(s, D(2025, 3, 1))
    assert [w.redemption_date for w in cb.calls] == [D(2027, 1, 15)]  # past call dropped
    w = cb.calls[0]
    assert w.cf[-1] == pytest.approx(3.5 + 101.0) and len(w.t) == 4


def test_settlement_date_uses_calendar_and_lag():
    s = spec(calendar="IN", settlement_lag=1)
    assert settlement_date(s, D(2026, 1, 23)) == D(2026, 1, 27)


def test_compile_cache_and_store_layout():
    cache = CompileCache(maxsize=2)
    a, b = spec(bond_id="A"), spec(bond_id="B", coupon_rate=0.05)
    x1 = cache.get(a, D(2025, 3, 1))
    assert cache.get(a, D(2025, 3, 1)) is x1 and cache.hits == 1 and cache.misses == 1
    cache.get(b, D(2025, 3, 1))
    cache.get(a, D(2025, 3, 2))  # evicts the least recently used entry
    assert len(cache._compiled) == 2
    store = build_store([x1, cache.get(b, D(2025, 3, 1))])
    assert store.offsets[0] == 0 and store.offsets[-1] == store.n_cashflows == x1.t.size + store.bonds[1].t.size
    assert np.array_equal(store.t[: x1.t.size], x1.t)
    assert build_store([]).size == 0


def test_compile_universe_records_rejections():
    rep = compile_universe([spec(bond_id="OK"), spec(bond_id="OLD", maturity_date=D(2025, 1, 15))], D(2026, 1, 1))
    assert rep.store.size == 0 or rep.store.bonds[0].spec.bond_id == "OK"
    rep = compile_universe([spec(bond_id="OK"), spec(bond_id="OLD", issue_date=D(2020, 1, 15),
                                                       maturity_date=D(2025, 1, 15))], D(2025, 6, 1))
    assert [b.spec.bond_id for b in rep.store.bonds] == ["OK"]
    assert rep.rejected[0][:2] == ("OLD", "INVALID_SETTLEMENT")


# ---------------------------------------------------------------- kernels
def test_par_bond_prices_at_100():
    s = spec(day_count=DayCount.THIRTY_360, frequency=1, coupon_rate=0.04)
    cb = compile_bond(s, D(2024, 1, 15))
    assert K.dirty_from_yield(cb.t, cb.cf, 1.0, 0.04) == pytest.approx(100.0, abs=1e-12)


def test_zero_coupon_closed_form():
    t, cf = np.array([10.0]), np.array([100.0])
    assert K.dirty_from_yield(t, cf, 2.0, 0.07) == pytest.approx(100 / 1.035**10, rel=1e-14)
    p, mod, mac, cvx, dv01 = K.risk_from_yield(t, cf, 2.0, 0.07)
    assert mac == pytest.approx(5.0, rel=1e-14)  # zero-coupon Macaulay duration == maturity
    assert mod == pytest.approx(5.0 / 1.035, rel=1e-14)
    assert cvx == pytest.approx(10 * 11 / 4 / 1.035**2, rel=1e-13)
    assert dv01 == pytest.approx(mod * p * 1e-4, rel=1e-13)


def test_solver_round_trip_and_iterations():
    cb = compile_bond(spec(), D(2025, 5, 3))
    for y in (-0.01, 0.0, 0.03, 0.07, 0.25, 1.5):
        target = K.dirty_from_yield(cb.t, cb.cf, 2.0, y)
        ys, it, st = K.solve_yield(cb.t, cb.cf, 2.0, target, 0.07)
        assert st == K.STATUS_OK and abs(ys - y) < 1e-12 and it < 40


@pytest.mark.parametrize(
    "t,cf,target,status",
    [
        ([1.0], [100.0], 0.0, K.STATUS_BAD_INPUT),
        ([1.0], [100.0], -5.0, K.STATUS_BAD_INPUT),
        ([1.0], [100.0], math.nan, K.STATUS_BAD_INPUT),
        ([1.0], [100.0], math.inf, K.STATUS_BAD_INPUT),
        ([], [], 100.0, K.STATUS_BAD_INPUT),
        ([0.0], [100.0], 101.0, K.STATUS_NO_BRACKET),  # price independent of yield
        ([0.001], [100.0], 1e6, K.STATUS_NO_BRACKET),  # would need yield below -100%
        ([1.0], [100.0], 1e-300, K.STATUS_NO_BRACKET),  # would need yield above 1,000,000%
    ],
)
def test_solver_rejects_unattainable_or_bad_targets(t, cf, target, status):
    y, _, st = K.solve_yield(np.array(t, dtype=float), np.array(cf, dtype=float), 2.0, target, 0.05)
    assert st == status and math.isnan(y)


def test_price_undefined_below_minus_100_percent_per_period():
    assert math.isnan(K.dirty_from_yield(np.array([1.0]), np.array([100.0]), 2.0, -2.0))
    assert math.isnan(K.dirty_from_yield(np.array([1.0]), np.array([100.0]), 2.0, math.nan))


def test_analytic_risk_matches_finite_differences():
    cb = compile_bond(spec(coupon_rate=0.055), D(2025, 5, 3))
    y, h = 0.068, 1e-5
    p, mod, mac, cvx, dv01 = K.risk_from_yield(cb.t, cb.cf, 2.0, y)
    up = K.dirty_from_yield(cb.t, cb.cf, 2.0, y + h)
    dn = K.dirty_from_yield(cb.t, cb.cf, 2.0, y - h)
    assert mod == pytest.approx((dn - up) / (2 * h) / p, rel=1e-8)
    assert cvx == pytest.approx((up + dn - 2 * p) / (h * h) / p, rel=1e-4)
    assert mod == pytest.approx(mac / (1 + y / 2), rel=1e-14)


def test_batch_kernels_match_scalar_and_reference():
    cbs = [compile_bond(spec(bond_id=f"B{i}", coupon_rate=0.01 * i, frequency=f), D(2025, 5, 3))
           for i, f in zip(range(1, 9), [1, 2, 4, 12] * 2)]
    st = build_store(cbs)
    idx = np.arange(st.size, dtype=np.int64)
    y = np.linspace(0.02, 0.12, st.size)
    batch = K.batch_dirty_from_yield(st.offsets, st.t, st.cf, st.freq, idx, y)
    ref = baselines.py_batch_dirty(st.offsets, st.t, st.cf, st.freq, y)
    npy = baselines.numpy_batch_dirty(st.offsets, st.t, st.cf, st.freq, y)
    for i, cb in enumerate(cbs):
        assert batch[i] == K.dirty_from_yield(cb.t, cb.cf, float(cb.frequency), y[i])
    assert np.array_equal(batch, np.array(ref))  # bitwise: same operations in the same order
    assert np.allclose(batch, npy, rtol=1e-13, atol=0)
    ys, it, status = K.batch_solve_yield(st.offsets, st.t, st.cf, st.freq, idx, batch, st.coupon_rate.copy())
    assert np.all(status == K.STATUS_OK) and np.max(np.abs(ys - y)) < 1e-12
    sub = np.array([3, 1], dtype=np.int64)  # subsets keep alignment with idx
    assert np.array_equal(K.batch_dirty_from_yield(st.offsets, st.t, st.cf, st.freq, sub, y[sub]), batch[sub])


def test_curve_interpolation_and_par_yield():
    node_t = np.array([1.0, 2.0, 5.0])
    node_ld = -np.array([0.05, 0.055, 0.06]) * node_t
    assert K.interp_logdf(node_t, node_ld, 2.0) == node_ld[1]
    assert K.interp_logdf(node_t, node_ld, 0.5) == pytest.approx(-0.05 * 0.5)  # flat short end
    assert K.interp_logdf(node_t, node_ld, 10.0) == pytest.approx(-0.06 * 10.0)  # flat long end
    mid = K.interp_logdf(node_t, node_ld, 3.5)
    assert mid == pytest.approx(0.5 * (node_ld[1] + node_ld[2]))
    flat_t = np.array([1.0, 30.0])
    flat_ld = -0.06 * flat_t
    # flat continuous 6% <=> semi-annual par yield 2*(e^0.03 - 1)
    assert K.par_yield(flat_t, flat_ld, 5.0, 2.0) == pytest.approx(2 * (math.exp(0.03) - 1), rel=1e-12)


def test_zspread_solver_status_codes():
    nt, nld = np.array([1.0, 10.0]), np.array([-0.05, -0.5])
    tau, cf = np.array([1.0, 2.0]), np.array([5.0, 105.0])
    p = K.curve_dirty(tau, cf, 0.0, nt, nld, 0.0123)
    z, _, st = K.solve_zspread(tau, cf, 0.0, nt, nld, p, 0.0)
    assert st == K.STATUS_OK and abs(z - 0.0123) < 1e-13
    assert K.solve_zspread(tau, cf, 0.0, nt, nld, -1.0, 0.0)[2] == K.STATUS_BAD_INPUT
    assert K.solve_zspread(np.array([0.0]), np.array([100.0]), 0.0, nt, nld, 50.0, 0.0)[2] == K.STATUS_NO_BRACKET
