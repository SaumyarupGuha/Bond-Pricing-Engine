"""Curve-relative analytics: Z-spread, G-spread, key-rate durations.

* Z-spread - the constant (continuously compounded) spread z added to the zero
  curve that reprices the bond:  dirty = sum cf_k DF(t_k) exp(-z tau_k).
  It is the market's credit/liquidity premium over the benchmark.
* G-spread - YTM minus the benchmark curve's par yield at the bond's maturity,
  in the bond's own compounding frequency (so the two are comparable).
* Key-rate durations - sensitivity to a 1bp bump of ONE curve node.  They tell
  you WHERE on the curve the risk sits.  With log-linear interpolation the
  key-rate durations sum to the parallel (effective) duration - an invariant
  the test suite checks.
"""

from __future__ import annotations

import numpy as np

from . import kernels as K
from .compiler import CompiledBond
from .curves import DiscountCurve
from .errors import SolverError

_BUMP_BP = 1.0


def curve_dirty(cb: CompiledBond, curve: DiscountCurve, z: float = 0.0) -> float:
    ts = curve.time(cb.settlement)
    return float(K.curve_dirty(cb.tau, cb.cf, ts, curve.node_t, curve.node_logdf, float(z)))


def z_spread(cb: CompiledBond, curve: DiscountCurve, dirty: float, guess: float = 0.0) -> float:
    ts = curve.time(cb.settlement)
    z, _, status = K.solve_zspread(cb.tau, cb.cf, ts, curve.node_t, curve.node_logdf, float(dirty), float(guess))
    if status != K.STATUS_OK:
        raise SolverError(f"{cb.spec.bond_id}: cannot solve Z-spread ({K.STATUS_NAMES[int(status)]})")
    return float(z)


def g_spread(cb: CompiledBond, curve: DiscountCurve, ytm: float) -> float:
    tenor = curve.time(cb.flows[-1].period.pay_date) - curve.time(cb.settlement)
    return float(ytm - curve.par_yield(tenor, cb.frequency))


def key_rate_durations(cb: CompiledBond, curve: DiscountCurve, z: float = 0.0) -> np.ndarray:
    """KRD_j = (P(-1bp at node j) - P(+1bp at node j)) / (2 * 1bp * P)."""
    p0 = curve_dirty(cb, curve, z)
    h = _BUMP_BP * 1e-4
    out = np.empty(curve.node_t.size)
    for j in range(curve.node_t.size):
        up = curve_dirty(cb, curve.bumped(+_BUMP_BP, j), z)
        dn = curve_dirty(cb, curve.bumped(-_BUMP_BP, j), z)
        out[j] = (dn - up) / (2.0 * h * p0)
    return out


def effective_duration(cb: CompiledBond, curve: DiscountCurve, z: float = 0.0) -> float:
    p0 = curve_dirty(cb, curve, z)
    h = _BUMP_BP * 1e-4
    up = curve_dirty(cb, curve.bumped(+_BUMP_BP), z)
    dn = curve_dirty(cb, curve.bumped(-_BUMP_BP), z)
    return (dn - up) / (2.0 * h * p0)
