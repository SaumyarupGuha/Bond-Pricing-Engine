"""COMPILE phase: (term sheet, settlement date) -> flat numeric arrays.

This is the slow, convention-heavy half of the engine.  It runs once per bond
per settlement date and is cached; the result feeds the fast kernels.

What gets computed at settlement date s
---------------------------------------
* remaining cash flows (payment date > s), scaled per 100 of OUTSTANDING face
  (the quoting basis for amortizing bonds, as in QuantLib);
* accrued interest  = notional x rate x yf(last coupon, s)   [seller's share of
  the next coupon]; inside the ex-coupon window the buyer will NOT receive
  the next coupon, so accrued is negative: -notional x rate x yf(s, next coupon);
* discount exponents t_k in coupon periods (street convention):
    t_1 = f x (yf(period) - yf(last coupon, s)) - fraction of the period left (E - A)
    t_k = t_{k-1} + 1                         - each further regular period
    t_k = t_{k-1} + f x yf_yield(stub)        - an irregular (stub) period
  Discounting uses the UNADJUSTED coupon dates (ICMA/street convention);
* tau_k = ACT/365F years from s to each payment date (for curve discounting);
* call "workouts": the cash flows assuming the bond is called on each call
  date (used for yield-to-worst).
"""

from __future__ import annotations

import gc
from collections import OrderedDict
from dataclasses import dataclass
from datetime import date, timedelta
from threading import Lock

import numpy as np

from .calendar import get_calendar
from .cashflows import CashFlow, build_cashflows
from .daycount import get_day_counter
from .errors import BondEngineError, SettlementError
from .termsheet import BondSpec


def _frozen(values: list[float]) -> np.ndarray:
    """Arrays here are immutable BY CONTRACT (never written after compile; a
    test asserts it).  We deliberately do not set NumPy's read-only flag:
    Numba treats read-only arrays as a distinct type and would compile every
    kernel twice, doubling JIT warm-up time."""
    return np.asarray(values, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class Workout:
    """Cash flows to one possible redemption date (a call or final maturity)."""

    redemption_date: date
    redemption_price: float  # per 100 face
    t: np.ndarray
    cf: np.ndarray


@dataclass(frozen=True, slots=True)
class CompiledBond:
    spec: BondSpec
    settlement: date
    flows: tuple[CashFlow, ...]  # remaining flows
    t: np.ndarray  # discount exponents, coupon periods
    cf: np.ndarray  # amounts per 100 outstanding (coupon dropped if ex-coupon)
    tau: np.ndarray  # ACT/365F years from settlement to payment dates
    accrued: float  # per 100 outstanding (negative inside ex-coupon window)
    outstanding: float  # per 100 original face
    ex_coupon: bool
    previous_coupon_date: date
    next_coupon_date: date
    calls: tuple[Workout, ...]

    @property
    def frequency(self) -> int:
        return self.spec.frequency

    @property
    def maturity_workout(self) -> Workout:
        return Workout(self.spec.maturity_date, self.spec.redemption_pct, self.t, self.cf)


def settlement_date(spec: BondSpec, trade_date: date) -> date:
    return get_calendar(spec.calendar).advance(trade_date, spec.settlement_lag)


def compile_bond(spec: BondSpec, settlement: date, flows: tuple[CashFlow, ...] | None = None) -> CompiledBond:
    if settlement < spec.issue_date:
        raise SettlementError(f"{spec.bond_id}: settlement {settlement} is before issue {spec.issue_date}")
    if settlement >= spec.maturity_date:
        raise SettlementError(f"{spec.bond_id}: bond matured ({spec.maturity_date}) on/before settlement {settlement}")
    if flows is None:
        flows = build_cashflows(spec)
    future = tuple(f for f in flows if f.period.pay_date > settlement)
    if not future:
        raise SettlementError(f"{spec.bond_id}: no cash flows remain after {settlement}")

    dc = get_day_counter(spec.day_count)
    ydc = get_day_counter(spec.yield_day_count)
    mat = spec.maturity_date
    freq = spec.frequency
    current = future[0]
    p0 = current.period
    notional = current.notional
    scale = 100.0 / notional

    ex = spec.ex_coupon_days > 0 and settlement >= p0.pay_date - timedelta(days=spec.ex_coupon_days)
    if ex:
        accrued = (
            -notional * spec.coupon_rate * dc.year_fraction(settlement, p0.acc_end, p0.ref_start, p0.ref_end, mat)
            if settlement < p0.acc_end
            else 0.0
        )
    elif settlement > p0.acc_start:
        end = min(settlement, p0.acc_end)
        accrued = notional * spec.coupon_rate * dc.year_fraction(p0.acc_start, end, p0.ref_start, p0.ref_end, mat)
    else:
        accrued = 0.0

    t: list[float] = []
    amounts: list[float] = []
    prev = 0.0
    for j, flow in enumerate(future):
        p = flow.period
        if j == 0:
            # Fraction of the current period still to run, as E - A (SIFMA):
            # full-period fraction minus the elapsed (accrued) fraction.  For
            # ACT conventions this equals yf(settle, next coupon); for 30/360,
            # whose day counts are NOT additive around the 31st, only E - A
            # guarantees "elapsed + remaining == exactly one period".
            if settlement < p.acc_end:
                whole = ydc.year_fraction(p.acc_start, p.acc_end, p.ref_start, p.ref_end, mat)
                elapsed = ydc.year_fraction(p.acc_start, settlement, p.ref_start, p.ref_end, mat)
                tj = freq * (whole - elapsed)
            else:
                tj = 0.0
        elif p.regular:
            tj = prev + 1.0
        else:
            tj = prev + freq * ydc.year_fraction(p.acc_start, p.acc_end, p.ref_start, p.ref_end, mat)
        coupon = 0.0 if (j == 0 and ex) else flow.coupon
        t.append(tj)
        amounts.append((coupon + flow.principal) * scale)
        prev = tj
    tau = [(f.period.pay_date - settlement).days / 365.0 for f in future]

    calls: list[Workout] = []
    end_index = {f.period.acc_end: j for j, f in enumerate(future)}
    for call_date, call_price in spec.call_schedule:
        j = end_index.get(call_date)
        if j is None:
            continue  # call date already passed
        flow = future[j]
        coupon = 0.0 if (j == 0 and ex) else flow.coupon
        cf_call = amounts[:j] + [(coupon + flow.notional * call_price / 100.0) * scale]
        calls.append(Workout(call_date, call_price, _frozen(t[: j + 1]), _frozen(cf_call)))

    return CompiledBond(
        spec=spec,
        settlement=settlement,
        flows=future,
        t=_frozen(t),
        cf=_frozen(amounts),
        tau=_frozen(tau),
        accrued=accrued * scale,
        outstanding=notional,
        ex_coupon=ex,
        previous_coupon_date=p0.acc_start,
        next_coupon_date=p0.acc_end,
        calls=tuple(calls),
    )


# ---------------------------------------------------------------- caching
class CompileCache:
    """Thread-safe LRU cache.  Schedules depend only on the term sheet; compiled
    arrays depend on (term sheet, settlement).  Intraday, settlement is fixed,
    so every market tick reuses the compiled arrays: compile once, price often."""

    def __init__(self, maxsize: int = 1_000_000) -> None:
        self.maxsize = maxsize
        self._flows: OrderedDict[str, tuple[CashFlow, ...]] = OrderedDict()
        self._compiled: OrderedDict[tuple[str, date], CompiledBond] = OrderedDict()
        self._lock = Lock()
        self.hits = 0
        self.misses = 0

    def get(self, spec: BondSpec, settlement: date) -> CompiledBond:
        h = spec.spec_hash
        key = (h, settlement)
        with self._lock:
            hit = self._compiled.get(key)
            if hit is not None:
                self._compiled.move_to_end(key)
                self.hits += 1
                return hit
            flows = self._flows.get(h)
            self.misses += 1
        if flows is None:
            flows = build_cashflows(spec)
        compiled = compile_bond(spec, settlement, flows)
        with self._lock:
            self._flows[h] = flows
            self._compiled[key] = compiled
            for od in (self._flows, self._compiled):
                while len(od) > self.maxsize:
                    od.popitem(last=False)
        return compiled


# ---------------------------------------------------------------- CSR store
@dataclass(frozen=True)
class CashFlowStore:
    """Struct-of-arrays (CSR) layout for the whole universe.

    Bond b's cash flows live at [offsets[b], offsets[b+1]) in t/cf/tau.  Unlike
    a padded N x max_cf matrix this wastes no memory when 1-year bills sit next
    to 40-year monthly bonds, and each bond's data is contiguous (cache friendly)."""

    bonds: tuple[CompiledBond, ...]
    offsets: np.ndarray
    t: np.ndarray
    cf: np.ndarray
    tau: np.ndarray
    freq: np.ndarray
    accrued: np.ndarray
    coupon_rate: np.ndarray

    @property
    def size(self) -> int:
        return len(self.bonds)

    @property
    def n_cashflows(self) -> int:
        return int(self.offsets[-1])


def build_store(bonds: list[CompiledBond] | tuple[CompiledBond, ...]) -> CashFlowStore:
    counts = np.array([b.t.shape[0] for b in bonds], dtype=np.int64)
    offsets = np.zeros(len(bonds) + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    if bonds:
        t = np.concatenate([b.t for b in bonds])
        cf = np.concatenate([b.cf for b in bonds])
        tau = np.concatenate([b.tau for b in bonds])
    else:
        t = cf = tau = np.zeros(0)
    store = CashFlowStore(
        bonds=tuple(bonds),
        offsets=offsets,
        t=t,
        cf=cf,
        tau=tau,
        freq=np.array([float(b.frequency) for b in bonds]),
        accrued=np.array([b.accrued for b in bonds]),
        coupon_rate=np.array([b.spec.coupon_rate for b in bonds]),
    )
    return store


def gc_paused():
    """Bulk compile allocates millions of small long-lived objects; CPython's
    cyclic GC would repeatedly re-scan them (measured ~45% of compile time).
    None of them form reference cycles, so pausing GC here is safe."""
    return _GcPause()


class _GcPause:
    def __enter__(self) -> None:
        self._was_enabled = gc.isenabled()
        gc.disable()

    def __exit__(self, *exc: object) -> None:
        if self._was_enabled:
            gc.enable()


@dataclass(frozen=True)
class CompileReport:
    store: CashFlowStore
    rejected: tuple[tuple[str, str, str], ...]  # (bond_id, code, message)


def compile_universe(
    specs: list[BondSpec], trade_date: date, cache: CompileCache | None = None
) -> CompileReport:
    """Compile every spec; failures become typed rejections, never exceptions."""
    cache = cache or CompileCache()
    ok: list[CompiledBond] = []
    rejected: list[tuple[str, str, str]] = []
    with gc_paused():
        for spec in specs:
            try:
                ok.append(cache.get(spec, settlement_date(spec, trade_date)))
            except BondEngineError as exc:
                rejected.append((spec.bond_id, exc.code, exc.message))
    return CompileReport(build_store(ok), tuple(rejected))
