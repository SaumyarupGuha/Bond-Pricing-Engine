"""Discount curves: bootstrapping, interpolation, bumping.

A discount curve answers "what is 1 rupee paid at time t worth today?" (the
discount factor DF(t)).  We store nodes as (t, log DF(t)) and interpolate
log-linearly, i.e. linearly in r(t)*t.  That gives piecewise-flat forward
rates, strictly positive DFs, and local behaviour (moving one quote only moves
the curve next to it) - the properties a pricing curve needs.

Bootstrapping par yields
------------------------
A par yield c_T says "a bond paying coupon c (f times a year) maturing at T
prices at exactly 1".  Solving node by node, shortest first:

    1 = c * sum_i alpha_i * DF(tau_i) + DF(T)

Earlier nodes are already known, so the only unknown is DF(T) (which also
drives the interpolated DFs between the previous node and T).  The left side
is monotone in log DF(T), so Brent's method finds the unique root.

Time is measured in ACT/365F years from the curve's reference date.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

import numpy as np

from . import kernels as K
from .errors import CurveError
from .numerics import brent

_KINDS = ("zero", "par")


@dataclass(frozen=True, slots=True)
class CurveInstrument:
    kind: str  # "zero": continuously-compounded zero rate; "par": par-bond yield
    tenor: float  # years
    rate: float  # decimal
    frequency: int = 2  # coupon frequency for par instruments

    def __post_init__(self) -> None:
        if self.kind not in _KINDS:
            raise CurveError(f"instrument kind must be one of {_KINDS}, got {self.kind!r}")
        if not (math.isfinite(self.tenor) and 0.0 < self.tenor <= 100.0):
            raise CurveError(f"tenor must be in (0, 100] years, got {self.tenor!r}")
        if not (math.isfinite(self.rate) and -0.2 <= self.rate <= 1.0):
            raise CurveError(f"rate must be in [-20%, 100%], got {self.rate!r}")
        if self.frequency not in (1, 2, 4, 12):
            raise CurveError(f"par frequency must be 1, 2, 4 or 12, got {self.frequency!r}")


def _coupon_times(tenor: float, frequency: int) -> tuple[np.ndarray, np.ndarray]:
    """Coupon times generated backward from ``tenor`` (short first period)."""
    step = 1.0 / frequency
    times = []
    k = 0
    while True:
        tk = tenor - k * step
        if tk <= 1e-9:
            break
        times.append(tk)
        k += 1
    times = np.array(sorted(times))
    accruals = np.diff(np.concatenate(([0.0], times)))
    return times, accruals


@dataclass(frozen=True)
class DiscountCurve:
    curve_id: str
    reference_date: date
    node_t: np.ndarray
    node_logdf: np.ndarray
    instruments: tuple[CurveInstrument, ...] = ()

    def __post_init__(self) -> None:
        if self.node_t.ndim != 1 or self.node_t.shape != self.node_logdf.shape or self.node_t.size == 0:
            raise CurveError(f"{self.curve_id}: node arrays must be equal-length, non-empty 1-D arrays")
        if not np.all(np.isfinite(self.node_t)) or not np.all(np.isfinite(self.node_logdf)):
            raise CurveError(f"{self.curve_id}: nodes must be finite")
        if self.node_t[0] <= 0 or np.any(np.diff(self.node_t) <= 0):
            raise CurveError(f"{self.curve_id}: node times must be positive and strictly increasing")

    # ------------------------------------------------------------ queries
    def time(self, d: date) -> float:
        return (d - self.reference_date).days / 365.0

    def log_discount(self, t: float) -> float:
        return float(K.interp_logdf(self.node_t, self.node_logdf, float(t)))

    def discount(self, t: float) -> float:
        return math.exp(self.log_discount(t))

    def zero_rate(self, t: float) -> float:
        """Continuously-compounded zero rate."""
        if t <= 0:
            return float(-self.node_logdf[0] / self.node_t[0])
        return -self.log_discount(t) / t

    def par_yield(self, tenor: float, frequency: int) -> float:
        """Model par yield for a bond of ``tenor`` years paying ``frequency``
        coupons a year: c = (1 - DF(T)) / sum alpha_i DF(tau_i)."""
        return float(K.par_yield(self.node_t, self.node_logdf, float(tenor), float(frequency)))

    # ------------------------------------------------------------ scenarios
    def bumped(self, bp: float, node: int | None = None) -> "DiscountCurve":
        """Shift zero rates by ``bp`` basis points at one node (key-rate bump)
        or all nodes (parallel).  log DF_j -> log DF_j - bp*1e-4 * t_j."""
        shift = bp * 1e-4 * self.node_t
        if node is not None:
            mask = np.zeros_like(shift)
            mask[node] = 1.0
            shift = shift * mask
        return DiscountCurve(
            self.curve_id, self.reference_date, self.node_t.copy(), self.node_logdf - shift, self.instruments
        )

    def reprice_errors(self) -> list[float]:
        """Model-vs-quote error for each input instrument (should be ~0)."""
        errs = []
        for inst in self.instruments:
            if inst.kind == "zero":
                errs.append(self.zero_rate(inst.tenor) - inst.rate)
            else:
                errs.append(self.par_yield(inst.tenor, inst.frequency) - inst.rate)
        return errs


def bootstrap(curve_id: str, reference_date: date, instruments: list[CurveInstrument]) -> DiscountCurve:
    if not instruments:
        raise CurveError(f"{curve_id}: no instruments")
    insts = sorted(instruments, key=lambda i: i.tenor)
    tenors = [i.tenor for i in insts]
    if len(set(tenors)) != len(tenors):
        raise CurveError(f"{curve_id}: duplicate tenors {tenors}")
    node_t = np.array(tenors, dtype=np.float64)
    logdf = np.zeros_like(node_t)

    for j, inst in enumerate(insts):
        T = inst.tenor
        if inst.kind == "zero":
            logdf[j] = -inst.rate * T
            continue
        times, acc = _coupon_times(T, inst.frequency)
        nt = node_t[: j + 1]

        def par_error(x: float, j: int = j, nt: np.ndarray = nt, times=times, acc=acc, c=inst.rate) -> float:
            ld = logdf[: j + 1].copy()
            ld[j] = x
            pv = 0.0
            for tk, ak in zip(times, acc):
                pv += c * ak * math.exp(K.interp_logdf(nt, ld, tk))
            pv += math.exp(x)
            return pv - 1.0

        # log DF(T) for zero rates between -50% and +200%: always brackets
        try:
            logdf[j] = brent(par_error, -2.0 * T, 0.5 * T)
        except ValueError as exc:
            raise CurveError(f"{curve_id}: cannot bootstrap {inst}: {exc}") from None
    return DiscountCurve(curve_id, reference_date, node_t, logdf, tuple(insts))
