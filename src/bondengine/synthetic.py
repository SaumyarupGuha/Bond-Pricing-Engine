"""Seeded synthetic universes for out-of-sample testing, stress tests and benchmarks.

Nothing in the engine is fitted to these bonds: they are random draws across
every supported convention (all day counts, frequencies, calendars, stubs,
end-of-month rules, ex-coupon windows, amortization, calls).  Quotes are made
consistent by pricing each bond off a bootstrapped curve plus a random credit
spread, so tests can check the engine recovers the spread it was given.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta

import numpy as np

from .compiler import CompileCache, gc_paused, settlement_date
from .conventions import BusinessDayConvention, DayCount
from .curves import CurveInstrument, bootstrap
from .dates import add_months, is_end_of_month
from .errors import BondEngineError
from .marketdata import Quote
from .schedule import generate_schedule
from . import kernels as K
from .termsheet import BondSpec

_DAY_COUNTS = list(DayCount)
_BDCS = list(BusinessDayConvention)
_CALENDARS = ["IN", "WEEKENDS", "NULL"]
_FREQS = [1, 2, 4, 12]
_FREQ_P = [0.15, 0.6, 0.2, 0.05]


def _draw_spec(rng: np.random.Generator, bond_id: str, trade_date: date) -> BondSpec:
    freq = int(rng.choice(_FREQS, p=_FREQ_P))
    m = 12 // freq
    maturity = trade_date + timedelta(days=int(rng.integers(20, 40 * 365)))
    eom = bool(rng.random() < 0.1)
    if rng.random() < 0.15:  # month-end maturity to exercise the EOM rule
        maturity = date(maturity.year, maturity.month, 28) if maturity.month == 2 else add_months(
            date(maturity.year, maturity.month, 1), 1
        ) - timedelta(days=1)
    issue = trade_date - timedelta(days=int(rng.integers(0, 15 * 365)))
    if issue >= maturity - timedelta(days=10):
        issue = maturity - timedelta(days=int(rng.integers(10, 400)))
    coupon = 0.0 if rng.random() < 0.05 else round(float(rng.uniform(0.01, 0.15)), 4)
    roll_eom = eom and is_end_of_month(maturity)
    kwargs: dict = dict(
        bond_id=bond_id,
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=coupon,
        frequency=freq,
        day_count=_DAY_COUNTS[int(rng.integers(len(_DAY_COUNTS)))],
        business_day_convention=_BDCS[int(rng.integers(len(_BDCS)))],
        calendar=_CALENDARS[int(rng.integers(len(_CALENDARS)))],
        settlement_lag=int(rng.choice([0, 1, 2], p=[0.1, 0.7, 0.2])),
        end_of_month=eom,
        ex_coupon_days=int(rng.integers(1, 11)) if rng.random() < 0.15 else 0,
        curve_id=str(rng.choice(["GSEC", "SDL", ""], p=[0.7, 0.2, 0.1])) or None,
    )
    # on-cycle dates (backward from maturity) strictly inside (issue, maturity)
    cycle = []
    k = 1
    while True:
        d = add_months(maturity, -k * m, eom=roll_eom)
        if d <= issue:
            break
        cycle.append(d)
        k += 1
    cycle.reverse()
    r = rng.random()
    if cycle and r < 0.15:
        # long front stub (skip one on-cycle date) or explicit short one
        kwargs["first_coupon_date"] = cycle[1] if len(cycle) > 1 and rng.random() < 0.5 else cycle[0]
    elif r < 0.25:
        fwd_eom = eom and is_end_of_month(issue)
        cands = []
        k = 1
        while True:
            d = add_months(issue, k * m, eom=fwd_eom)
            if d >= maturity:
                break
            cands.append(d)
            k += 1
        if cands:
            kwargs["penultimate_coupon_date"] = cands[-1]
    spec = BondSpec(**kwargs)
    coupon_dates = [p.acc_end for p in generate_schedule(spec)[:-1]]
    future = [d for d in coupon_dates if d > trade_date + timedelta(days=5)]
    extras: dict = {}
    if coupon_dates and rng.random() < 0.1:
        picks = sorted(rng.choice(len(coupon_dates), size=min(3, len(coupon_dates)), replace=False))
        extras["amortization"] = tuple((coupon_dates[i], round(float(rng.uniform(0.1, 0.25)), 4)) for i in picks)
    if future and rng.random() < 0.15:
        picks = sorted(rng.choice(len(future), size=min(int(rng.integers(1, 5)), len(future)), replace=False))
        extras["call_schedule"] = tuple((future[i], round(float(rng.uniform(100.0, 103.0)), 2)) for i in picks)
    if extras:
        spec = BondSpec(**{**kwargs, **extras})
    return spec


def generate_universe(
    n: int, seed: int, trade_date: date, prefix: str = "SYN", cache: CompileCache | None = None
) -> list[BondSpec]:
    """``n`` random valid bonds.  Pass the same ``cache`` to the engine so each
    bond is compiled only once."""
    rng = np.random.default_rng(seed)
    cache = cache if cache is not None else CompileCache()
    specs: list[BondSpec] = []
    with gc_paused():
        _fill(specs, n, rng, prefix, trade_date, cache)
    return specs


def _fill(specs, n, rng, prefix, trade_date, cache) -> None:
    i = 0
    while len(specs) < n:
        bond_id = f"{prefix}{len(specs):07d}"
        for _ in range(20):
            try:
                spec = _draw_spec(rng, bond_id, trade_date)
                cache.get(spec, settlement_date(spec, trade_date))
                specs.append(spec)
                break
            except BondEngineError:
                continue
        i += 1
        if i > 3 * n + 100:  # pragma: no cover - would indicate a generator bug
            raise RuntimeError("synthetic generator failed to produce valid bonds")


def generate_curves(seed: int, level: float = 0.068) -> dict[str, list[CurveInstrument]]:
    rng = np.random.default_rng(seed)
    tenors = [0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30, 40]
    shape = rng.uniform(0.004, 0.012)
    gsec = [CurveInstrument("par", float(t), round(level + shape * (1 - np.exp(-t / 6.0)), 6), 2) for t in tenors]
    sdl_spread = rng.uniform(0.003, 0.006)
    sdl = [CurveInstrument("par", i.tenor, round(i.rate + sdl_spread, 6), 2) for i in gsec]
    return {"GSEC": gsec, "SDL": sdl}


def generate_quotes(
    specs: list[BondSpec],
    trade_date: date,
    curve_instruments: dict[str, list[CurveInstrument]],
    seed: int,
    cache: CompileCache | None = None,
    truth: dict[str, tuple[str, float]] | None = None,
) -> list[Quote]:
    """Price each bond off its curve + a random Z-spread, then quote around it.

    If ``truth`` is given it receives bond_id -> ("z_spread", z) or ("ytm", y):
    the hidden value the engine should recover from the quote."""
    rng = np.random.default_rng(seed)
    cache = cache if cache is not None else CompileCache()
    as_of = datetime.combine(trade_date, time(17, 0))
    curves = {cid: bootstrap(cid, trade_date, insts) for cid, insts in curve_instruments.items()}
    quotes: list[Quote] = []
    for spec in specs:
        cb = cache.get(spec, settlement_date(spec, trade_date))
        f = float(spec.frequency)
        curve = curves.get(spec.curve_id or "")
        if curve is not None:
            z = float(rng.uniform(0.0, 0.03))
            dirty = float(K.curve_dirty(cb.tau, cb.cf, curve.time(cb.settlement), curve.node_t, curve.node_logdf, z))
            y, _, _ = K.solve_yield(cb.t, cb.cf, f, dirty, 0.07)
            if truth is not None:
                truth[spec.bond_id] = ("z_spread", z)
        else:
            y = float(rng.uniform(0.04, 0.12))
            dirty = float(K.dirty_from_yield(cb.t, cb.cf, f, y))
            if truth is not None:
                truth[spec.bond_id] = ("ytm", y)
        ts = as_of - timedelta(minutes=int(rng.integers(0, 600)))
        if rng.random() < 0.6:
            clean = dirty - cb.accrued
            half = float(rng.uniform(0.01, 0.08))
            quotes.append(Quote(spec.bond_id, "clean_price", round(clean - half, 6), round(clean + half, 6), ts))
        else:
            half = float(rng.uniform(0.00005, 0.0003))
            quotes.append(Quote(spec.bond_id, "yield", round(float(y) + half, 8), round(float(y) - half, 8), ts))
    return quotes
