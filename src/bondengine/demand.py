"""Price elasticity of demand for bonds.

Two complementary notions are provided (and explained in the interview guide):

1. Yield elasticity of price (a pure-math property of the bond):
       E_y = (dP/P) / (dy/y) = -D_mod * y
   "If yields rise 1% in relative terms (7.00% -> 7.07%), price falls E_y %."

2. Investor demand elasticity (an empirical market property, relevant to a
   primary-issuance marketplace): how much quantity investors bid for as the
   price changes.  We fit the constant-elasticity model

       Q = A * P^(-eps)      <=>      ln Q = ln A - eps * ln P + noise

   by ordinary least squares on (price, quantity) observations (RFQs, bids).
   eps > 0 means demand falls as price rises.  Standard errors are HC1
   heteroskedasticity-robust (White), because bid sizes are noisier for
   some price levels than others; we report a 95% confidence interval rather
   than a bare point estimate.

``implied_clearing_price`` inverts the fitted curve: the price at which the
expected demand equals a target issue size, P* = (A / Q_target)^(1/eps).
Nothing here is hard-coded: eps is always estimated from the data supplied.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

from .errors import DemandModelError

MIN_OBSERVATIONS = 30  # the CI uses the large-sample normal approximation


def yield_elasticity(modified_duration: float, y: float) -> float:
    return -modified_duration * y


@dataclass(frozen=True, slots=True)
class ElasticityFit:
    epsilon: float
    log_a: float
    se_epsilon: float  # HC1 robust standard error
    ci_low: float
    ci_high: float
    r_squared: float
    n: int
    confidence: float

    def expected_quantity(self, price: float) -> float:
        return math.exp(self.log_a - self.epsilon * math.log(price))


def fit_constant_elasticity(prices, quantities, confidence: float = 0.95) -> ElasticityFit:
    p = np.asarray(prices, dtype=np.float64)
    q = np.asarray(quantities, dtype=np.float64)
    if p.shape != q.shape or p.ndim != 1:
        raise DemandModelError("prices and quantities must be 1-D arrays of equal length")
    if p.size < MIN_OBSERVATIONS:
        raise DemandModelError(f"need at least {MIN_OBSERVATIONS} observations, got {p.size}")
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(q))) or np.any(p <= 0) or np.any(q <= 0):
        raise DemandModelError("prices and quantities must be finite and strictly positive")
    if not 0.5 < confidence < 1.0:
        raise DemandModelError("confidence must be in (0.5, 1)")
    x = np.log(p)
    yv = np.log(q)
    if np.ptp(x) < 1e-12:
        raise DemandModelError("prices have no variation: elasticity is not identified")

    n = p.size
    X = np.column_stack([np.ones(n), x])
    beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
    resid = yv - X @ beta
    xtx_inv = np.linalg.inv(X.T @ X)
    meat = (X * resid[:, None] ** 2).T @ X
    cov = xtx_inv @ meat @ xtx_inv * (n / (n - 2))  # HC1 small-sample correction
    se_slope = math.sqrt(max(cov[1, 1], 0.0))
    ss_tot = float(np.sum((yv - yv.mean()) ** 2))
    r2 = 1.0 - float(resid @ resid) / ss_tot if ss_tot > 0 else 0.0
    zcrit = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    eps = -float(beta[1])
    return ElasticityFit(
        epsilon=eps,
        log_a=float(beta[0]),
        se_epsilon=se_slope,
        ci_low=eps - zcrit * se_slope,
        ci_high=eps + zcrit * se_slope,
        r_squared=r2,
        n=n,
        confidence=confidence,
    )


def implied_clearing_price(fit: ElasticityFit, target_quantity: float) -> float:
    if not (math.isfinite(target_quantity) and target_quantity > 0):
        raise DemandModelError("target_quantity must be positive")
    if fit.epsilon <= 0:
        raise DemandModelError("fitted elasticity is not positive: demand curve does not slope down")
    return math.exp((fit.log_a - math.log(target_quantity)) / fit.epsilon)


def simulate_demand(
    rng: np.random.Generator,
    n: int,
    epsilon: float,
    log_a: float,
    price_low: float = 95.0,
    price_high: float = 105.0,
    noise_sigma: float = 0.15,
    heteroskedastic: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic (price, quantity) data from a KNOWN elasticity - used to prove
    the estimator recovers the truth and its CI has the advertised coverage."""
    p = rng.uniform(price_low, price_high, n)
    sigma = noise_sigma * (0.5 + (p - price_low) / (price_high - price_low)) if heteroskedastic else noise_sigma
    q = np.exp(log_a - epsilon * np.log(p) + rng.normal(0.0, 1.0, n) * sigma)
    return p, q
