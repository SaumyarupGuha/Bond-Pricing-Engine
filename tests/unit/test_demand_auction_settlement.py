"""Demand elasticity estimation, uniform-price auction, decimal settlement."""

import math
from decimal import Decimal

import numpy as np
import pytest
from hypothesis import given, strategies as st

from bondengine.auction import Bid, clear_uniform_price
from bondengine.demand import (
    fit_constant_elasticity,
    implied_clearing_price,
    simulate_demand,
    yield_elasticity,
)
from bondengine.errors import AuctionError, DemandModelError, SettlementError
from bondengine.settlement import trade_settlement

LOG_A = math.log(100) + 12 * math.log(100)


def test_estimator_recovers_known_elasticity():
    rng = np.random.default_rng(0)
    p, q = simulate_demand(rng, 2000, 12.0, LOG_A, noise_sigma=0.05)
    fit = fit_constant_elasticity(p, q)
    assert fit.ci_low < 12.0 < fit.ci_high and abs(fit.epsilon - 12.0) < 0.3
    assert fit.r_squared > 0.5 and fit.n == 2000
    assert fit.expected_quantity(100.0) == pytest.approx(100.0, rel=0.05)


def test_confidence_interval_coverage_is_calibrated():
    """A 95% CI must contain the truth ~95% of the time (heteroskedastic noise)."""
    rng = np.random.default_rng(42)
    hits = 0
    trials = 400
    for _ in range(trials):
        p, q = simulate_demand(rng, 150, 12.0, LOG_A, heteroskedastic=True)
        f = fit_constant_elasticity(p, q)
        hits += f.ci_low <= 12.0 <= f.ci_high
    assert 0.92 <= hits / trials <= 0.98


def test_implied_clearing_price_inverts_the_curve():
    rng = np.random.default_rng(1)
    fit = fit_constant_elasticity(*simulate_demand(rng, 500, 8.0, math.log(50) + 8 * math.log(100)))
    p = implied_clearing_price(fit, 70.0)
    assert fit.expected_quantity(p) == pytest.approx(70.0, rel=1e-10)
    with pytest.raises(DemandModelError):
        implied_clearing_price(fit, 0.0)


@pytest.mark.parametrize(
    "prices,quantities",
    [
        (np.full(10, 100.0), np.full(10, 5.0)),  # too few observations
        (np.full(40, 100.0), np.arange(1, 41.0)),  # no price variation
        (np.linspace(99, 101, 40), -np.ones(40)),  # non-positive quantity
        (np.linspace(99, 101, 40), np.full(39, 1.0)),  # length mismatch
    ],
)
def test_estimator_input_validation(prices, quantities):
    with pytest.raises(DemandModelError):
        fit_constant_elasticity(prices, quantities)


def test_upward_sloping_demand_cannot_be_inverted():
    p = np.linspace(95, 105, 60)
    fit = fit_constant_elasticity(p, p**2)  # demand rising with price
    assert fit.epsilon < 0
    with pytest.raises(DemandModelError):
        implied_clearing_price(fit, 10.0)


def test_yield_elasticity():
    assert yield_elasticity(7.0, 0.07) == pytest.approx(-0.49)


# ---------------------------------------------------------------- auction
def test_auction_example_with_pro_rata_at_cutoff():
    bids = [Bid("A", 0.0700, 100), Bid("B", 0.0705, 200), Bid("C", 0.0710, 300), Bid("D", 0.0710, 100),
            Bid("E", 0.0720, 500)]
    r = clear_uniform_price(bids, 500)
    assert r.cutoff_yield == 0.0710
    assert r.allotments == (100, 200, 150, 50, 0)  # 200 left shared 3:1 at the cut-off
    assert r.total_allotted == 500 and r.pro_rata_fraction == 0.5 and not r.undersubscribed


def test_undersubscribed_auction_fills_everyone():
    r = clear_uniform_price([Bid("A", 0.07, 10), Bid("B", 0.08, 20)], 100)
    assert r.allotments == (10, 20) and r.cutoff_yield == 0.08 and r.undersubscribed


@pytest.mark.parametrize("bids,target", [([], 10), ([Bid("A", 0.07, 0)], 10), ([Bid("A", math.nan, 5)], 10),
                                         ([Bid("A", 0.07, 5)], 0), ([Bid("A", 0.07, 2.5)], 10)])
def test_auction_validation(bids, target):
    with pytest.raises(AuctionError):
        clear_uniform_price(bids, target)


@given(
    st.lists(st.tuples(st.sampled_from([0.069, 0.07, 0.0705, 0.071, 0.072]), st.integers(1, 1000)),
             min_size=1, max_size=40),
    st.integers(1, 20000),
)
def test_auction_invariants(raw, target):
    bids = [Bid(f"I{i}", y, a) for i, (y, a) in enumerate(raw)]
    r = clear_uniform_price(bids, target)
    total_bid = sum(b.amount for b in bids)
    assert r.total_allotted == sum(r.allotments) == min(target, total_bid)  # never over/under-allot
    for b, a in zip(bids, r.allotments):
        assert isinstance(a, int) and 0 <= a <= b.amount  # no double allocation
        if b.yield_ < r.cutoff_yield:
            assert a == b.amount
        if b.yield_ > r.cutoff_yield:
            assert a == 0


# ---------------------------------------------------------------- settlement
def test_decimal_settlement_is_exact():
    s = trade_settlement("10000000", 101.23456, 1.708333333)
    assert s.clean_price == Decimal("101.2346")  # rounded to 4dp as quoted
    assert s.principal == Decimal("10123460.00")
    assert s.accrued_interest == Decimal("170833.33")
    assert s.total == s.principal + s.accrued_interest == Decimal("10294293.33")
    neg = trade_settlement(5_000_000, 99.5, -0.25)  # ex-coupon: negative accrued
    assert neg.accrued_interest == Decimal("-12500.00") and neg.total == Decimal("4962500.00")


@pytest.mark.parametrize("args", [("0", 100, 1), ("1e6", -1, 0), ("abc", 100, 0), ("1e6", float("nan"), 0)])
def test_settlement_validation(args):
    with pytest.raises(SettlementError):
        trade_settlement(*args)
