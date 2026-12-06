"""Numerical hot path (Numba-compiled).

These functions see only flat float64 arrays - no dates, no Python objects -
which is what makes them fast.  All calendar/convention work happened earlier
in the *compile* phase (see ``compiler.py``).

Inputs per bond
---------------
t  : discount exponents in COUPON PERIODS (t_1 = fraction of the current period
     left, then +1 per regular period, + fraction for a stub)
cf : cash-flow amounts per 100 of outstanding face
f  : coupon frequency (compounding periods per year)

Street-convention price:   P(y) = sum_k cf_k * (1 + y/f) ** (-t_k)

We evaluate (1+y/f)^-t as exp(-t * log1p(y/f)): one log per bond, one exp per
cash flow, and log1p keeps full precision for small yields.

DETERMINISM: ``fastmath=False`` (no re-association of floating-point sums) and
every bond's sum runs sequentially inside one thread; threads never combine
partial sums.  So results are bit-identical for any thread count.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

STATUS_OK = 0
STATUS_NO_BRACKET = 1  # target price unattainable for any admissible yield/spread
STATUS_MAX_ITER = 2
STATUS_BAD_INPUT = 3

STATUS_NAMES = {
    STATUS_OK: "OK",
    STATUS_NO_BRACKET: "PRICE_OUT_OF_RANGE",
    STATUS_MAX_ITER: "SOLVER_MAX_ITER",
    STATUS_BAD_INPUT: "BAD_SOLVER_INPUT",
}

_MAX_ITER = 200
_YIELD_STEP_TOL = 1e-15  # relative step size at which Newton has converged
# Price-match tolerance.  Summing n cash flows carries ~n*eps relative rounding
# noise (n <= ~1200), so demanding more than 1e-12 could chase noise forever.
# After the tolerance is met we take ONE more Newton step ("polish"), which
# brings the yield to the precision floor set by the price rounding itself.
_PRICE_REL_TOL = 1e-12
_YIELD_HI_CAP = 1.0e4  # 1,000,000% - beyond this the input is nonsense
_JIT = dict(cache=True, fastmath=False, nogil=True)


# --------------------------------------------------------------------------
# yield <-> price
# --------------------------------------------------------------------------
@njit(**_JIT)
def dirty_from_yield(t, cf, f, y):
    x = y / f
    if not x > -1.0:  # per-period rate must exceed -100% (also catches NaN)
        return np.nan
    log_base = math.log1p(x)
    total = 0.0
    for k in range(t.shape[0]):
        total += cf[k] * math.exp(-t[k] * log_base)
    return total


@njit(**_JIT)
def price_and_moments(t, cf, f, y):
    """Return (P, S1, S2) with S1 = sum t*pv and S2 = sum t*(t+1)*pv.

    dP/dy    = -S1 / (f * (1+y/f))
    d2P/dy2  =  S2 / (f^2 * (1+y/f)^2)
    Macaulay = S1 / (f * P)   [years]
    """
    x = y / f
    if not x > -1.0:
        return np.nan, np.nan, np.nan
    log_base = math.log1p(x)
    p = 0.0
    s1 = 0.0
    s2 = 0.0
    for k in range(t.shape[0]):
        pv = cf[k] * math.exp(-t[k] * log_base)
        p += pv
        s1 += t[k] * pv
        s2 += t[k] * (t[k] + 1.0) * pv
    return p, s1, s2


@njit(**_JIT)
def risk_from_yield(t, cf, f, y):
    """Return (dirty, modified duration, Macaulay duration, convexity, DV01)."""
    p, s1, s2 = price_and_moments(t, cf, f, y)
    base = 1.0 + y / f
    dp = -s1 / (f * base)
    d2p = s2 / (f * f * base * base)
    mod = -dp / p
    mac = s1 / (f * p)
    cvx = d2p / p
    dv01 = -dp * 1e-4
    return p, mod, mac, cvx, dv01


@njit(**_JIT)
def solve_yield(t, cf, f, target, guess):
    """Yield such that dirty_from_yield(...) == target.

    Safeguarded Newton-Raphson.  P(y) is strictly decreasing and convex
    (positive cash flows), so Newton converges monotonically once it is left
    of the root.  We still keep a bracket [lo, hi] that always contains the
    root and fall back to bisection whenever a Newton step would leave it
    (e.g. a jump below y = -f where the price is undefined).  Converges for
    every attainable target; returns a status code otherwise.

    Returns (yield, iterations, status).
    """
    if t.shape[0] == 0 or not (target > 0.0) or not math.isfinite(target):
        return np.nan, 0, STATUS_BAD_INPUT
    lo = -0.999999 * f
    hi = 1.0
    while dirty_from_yield(t, cf, f, hi) >= target:
        hi *= 2.0
        if hi > _YIELD_HI_CAP:
            return np.nan, 0, STATUS_NO_BRACKET
    if dirty_from_yield(t, cf, f, lo) <= target:
        return np.nan, 0, STATUS_NO_BRACKET
    y = guess if (guess > lo and guess < hi) else 0.05
    for it in range(1, _MAX_ITER + 1):
        p, s1, s2 = price_and_moments(t, cf, f, y)
        g = p - target
        if g == 0.0:
            return y, it, STATUS_OK
        dp = -s1 / (f * (1.0 + y / f))
        y_new = y - g / dp if dp < 0.0 else np.nan
        if abs(g) <= _PRICE_REL_TOL * target:
            if y_new > lo and y_new < hi:
                return y_new, it, STATUS_OK  # polished
            return y, it, STATUS_OK
        if g > 0.0:
            lo = y  # price too high -> yield too low
        else:
            hi = y
        if not (y_new > lo and y_new < hi):
            y_new = 0.5 * (lo + hi)  # bisection fallback
        if abs(y_new - y) <= _YIELD_STEP_TOL * max(1.0, abs(y)):
            return y_new, it, STATUS_OK
        y = y_new
    return y, _MAX_ITER, STATUS_MAX_ITER


# --------------------------------------------------------------------------
# curve discounting and Z-spread
# --------------------------------------------------------------------------
@njit(**_JIT)
def interp_logdf(node_t, node_logdf, t):
    """Log-linear interpolation of discount factors (= linear in r*t).

    An implicit node (0, 0) anchors DF(0)=1; flat zero rate beyond the ends.
    Log-linear DFs give piecewise-flat forwards: simple, local, positive DFs.
    """
    n = node_t.shape[0]
    if t <= node_t[0]:
        return node_logdf[0] * t / node_t[0]
    if t >= node_t[n - 1]:
        return node_logdf[n - 1] * t / node_t[n - 1]
    j = np.searchsorted(node_t, t)  # node_t[j-1] < t <= node_t[j]
    t0 = node_t[j - 1]
    t1 = node_t[j]
    w = (t - t0) / (t1 - t0)
    return node_logdf[j - 1] + w * (node_logdf[j] - node_logdf[j - 1])


@njit(**_JIT)
def curve_dirty(tau, cf, t_settle, node_t, node_logdf, z):
    """PV at settlement: sum cf_k * DF(t_s+tau_k)/DF(t_s) * exp(-z*tau_k).

    ``tau`` = ACT/365F years from settlement to each payment date; ``z`` is a
    continuously-compounded spread over the zero curve (the Z-spread)."""
    base = interp_logdf(node_t, node_logdf, t_settle)
    total = 0.0
    for k in range(tau.shape[0]):
        ld = interp_logdf(node_t, node_logdf, t_settle + tau[k]) - base
        total += cf[k] * math.exp(ld - z * tau[k])
    return total


@njit(**_JIT)
def curve_dirty_and_slope(tau, cf, t_settle, node_t, node_logdf, z):
    base = interp_logdf(node_t, node_logdf, t_settle)
    p = 0.0
    slope = 0.0
    for k in range(tau.shape[0]):
        ld = interp_logdf(node_t, node_logdf, t_settle + tau[k]) - base
        pv = cf[k] * math.exp(ld - z * tau[k])
        p += pv
        slope -= tau[k] * pv
    return p, slope


@njit(**_JIT)
def solve_zspread(tau, cf, t_settle, node_t, node_logdf, target, guess):
    """Z-spread such that curve_dirty(...) == target (safeguarded Newton)."""
    if tau.shape[0] == 0 or not (target > 0.0) or not math.isfinite(target):
        return np.nan, 0, STATUS_BAD_INPUT
    lo = -1.0
    hi = 1.0
    while curve_dirty(tau, cf, t_settle, node_t, node_logdf, lo) <= target:
        lo *= 2.0
        if lo < -64.0:
            return np.nan, 0, STATUS_NO_BRACKET
    while curve_dirty(tau, cf, t_settle, node_t, node_logdf, hi) >= target:
        hi *= 2.0
        if hi > 64.0:
            return np.nan, 0, STATUS_NO_BRACKET
    z = guess if (guess > lo and guess < hi) else 0.0
    for it in range(1, _MAX_ITER + 1):
        p, slope = curve_dirty_and_slope(tau, cf, t_settle, node_t, node_logdf, z)
        g = p - target
        if g == 0.0:
            return z, it, STATUS_OK
        z_new = z - g / slope if slope < 0.0 else np.nan
        if abs(g) <= _PRICE_REL_TOL * target:
            if z_new > lo and z_new < hi:
                return z_new, it, STATUS_OK
            return z, it, STATUS_OK
        if g > 0.0:
            lo = z
        else:
            hi = z
        if not (z_new > lo and z_new < hi):
            z_new = 0.5 * (lo + hi)
        if abs(z_new - z) <= _YIELD_STEP_TOL * max(1.0, abs(z)):
            return z_new, it, STATUS_OK
        z = z_new
    return z, _MAX_ITER, STATUS_MAX_ITER


@njit(**_JIT)
def par_yield(node_t, node_logdf, tenor, f):
    """Curve-implied par yield: c = (1 - DF(T)) / sum alpha_k DF(tau_k), with
    coupon times generated backward from T (short first period)."""
    step = 1.0 / f
    annuity = 0.0
    k = 0
    while True:
        tk = tenor - k * step
        if tk <= 1e-9:
            break
        nxt = tenor - (k + 1) * step
        alpha = step if nxt > 1e-9 else tk
        annuity += alpha * math.exp(interp_logdf(node_t, node_logdf, tk))
        k += 1
    if annuity <= 0.0:
        return np.nan
    return (1.0 - math.exp(interp_logdf(node_t, node_logdf, tenor))) / annuity


@njit(parallel=True, **_JIT)
def batch_par_yield(node_t, node_logdf, tenors, freqs):
    n = tenors.shape[0]
    out = np.empty(n)
    for i in prange(n):
        out[i] = par_yield(node_t, node_logdf, tenors[i], freqs[i])
    return out


# --------------------------------------------------------------------------
# batch kernels over a CSR cash-flow store
#   bond b owns cash flows offsets[b] : offsets[b+1]
#   ``idx`` selects which bonds to process (full universe or an incremental subset);
#   per-bond inputs (y, target, guess, t_settle) are aligned with ``idx``.
# --------------------------------------------------------------------------
@njit(parallel=True, **_JIT)
def batch_dirty_from_yield(offsets, t, cf, freq, idx, y):
    n = idx.shape[0]
    out = np.empty(n)
    for i in prange(n):
        b = idx[i]
        a, e = offsets[b], offsets[b + 1]
        out[i] = dirty_from_yield(t[a:e], cf[a:e], freq[b], y[i])
    return out


@njit(parallel=True, **_JIT)
def batch_risk(offsets, t, cf, freq, idx, y):
    n = idx.shape[0]
    dirty = np.empty(n)
    mod = np.empty(n)
    mac = np.empty(n)
    cvx = np.empty(n)
    dv01 = np.empty(n)
    for i in prange(n):
        b = idx[i]
        a, e = offsets[b], offsets[b + 1]
        dirty[i], mod[i], mac[i], cvx[i], dv01[i] = risk_from_yield(t[a:e], cf[a:e], freq[b], y[i])
    return dirty, mod, mac, cvx, dv01


@njit(parallel=True, **_JIT)
def batch_solve_yield(offsets, t, cf, freq, idx, target, guess):
    n = idx.shape[0]
    y = np.empty(n)
    iters = np.empty(n, dtype=np.int64)
    status = np.empty(n, dtype=np.int64)
    for i in prange(n):
        b = idx[i]
        a, e = offsets[b], offsets[b + 1]
        y[i], iters[i], status[i] = solve_yield(t[a:e], cf[a:e], freq[b], target[i], guess[i])
    return y, iters, status


@njit(parallel=True, **_JIT)
def batch_curve_dirty(offsets, tau, cf, idx, t_settle, node_t, node_logdf, z):
    n = idx.shape[0]
    out = np.empty(n)
    for i in prange(n):
        b = idx[i]
        a, e = offsets[b], offsets[b + 1]
        out[i] = curve_dirty(tau[a:e], cf[a:e], t_settle[i], node_t, node_logdf, z[i])
    return out


@njit(parallel=True, **_JIT)
def batch_solve_zspread(offsets, tau, cf, idx, t_settle, node_t, node_logdf, target, guess):
    n = idx.shape[0]
    z = np.empty(n)
    iters = np.empty(n, dtype=np.int64)
    status = np.empty(n, dtype=np.int64)
    for i in prange(n):
        b = idx[i]
        a, e = offsets[b], offsets[b + 1]
        z[i], iters[i], status[i] = solve_zspread(
            tau[a:e], cf[a:e], t_settle[i], node_t, node_logdf, target[i], guess[i]
        )
    return z, iters, status


def warmup() -> None:
    """Trigger JIT compilation (cached to disk) so the first real call is fast.

    Numba compiles one machine-code version per argument *type signature*;
    production always passes C-contiguous writable float64/int64 arrays, so
    one call per kernel with those types covers everything."""
    offsets = np.array([0, 2], dtype=np.int64)
    t, cf, tau, freq = np.array([0.5, 1.5]), np.array([3.5, 103.5]), np.array([0.25, 0.75]), np.array([2.0])
    node_t = np.array([0.5, 1.0, 5.0])
    node_ld = -0.06 * node_t
    idx = np.array([0], dtype=np.int64)
    y = np.array([0.07])
    ts = np.array([0.01])
    zz = np.array([0.0])
    dirty = batch_dirty_from_yield(offsets, t, cf, freq, idx, y)
    batch_risk(offsets, t, cf, freq, idx, y)
    batch_solve_yield(offsets, t, cf, freq, idx, dirty, y)
    p = batch_curve_dirty(offsets, tau, cf, idx, ts, node_t, node_ld, zz)
    batch_solve_zspread(offsets, tau, cf, idx, ts, node_t, node_ld, p, zz)
    batch_par_yield(node_t, node_ld, np.array([3.0]), freq)
    solve_yield(t, cf, 2.0, 100.0, 0.07)
    solve_zspread(tau, cf, 0.0, node_t, node_ld, 100.0, 0.0)
    risk_from_yield(t, cf, 2.0, 0.07)
    curve_dirty(tau, cf, 0.0, node_t, node_ld, 0.0)
    par_yield(node_t, node_ld, 3.0, 2.0)
