"""Runtime invariant monitor.

The test suite proves the invariants on random inputs; this module re-checks
the cheap ones on EVERY production run, so a violation on live data is caught
and reported instead of silently published.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import kernels as K
from .engine import PricingEngine, PricingResult


@dataclass(frozen=True)
class InvariantCheck:
    name: str
    description: str
    checked: int
    violations: int

    @property
    def passed(self) -> bool:
        return self.violations == 0


def check_result(engine: PricingEngine, result: PricingResult) -> list[InvariantCheck]:
    store = engine.store
    ok = np.array([i for i, s in enumerate(result.status) if s == "OK"], dtype=np.int64)
    v = result.values
    checks: list[InvariantCheck] = []

    def add(name: str, desc: str, bad: int, n: int | None = None) -> None:
        checks.append(InvariantCheck(name, desc, int(ok.size if n is None else n), int(bad)))

    add(
        "conservation",
        "inputs == priced + rejected (no row silently dropped)",
        0 if result.n_input == result.n_ok + result.n_rejected else 1,
        result.n_input,
    )
    if ok.size == 0:
        return checks
    dirty, clean, acc = v["dirty"][ok], v["clean"][ok], v["accrued"][ok]
    add("dirty_eq_clean_plus_accrued", "dirty == clean + accrued", int(np.sum(np.abs(dirty - (clean + acc)) > 1e-9)))

    repriced = K.batch_dirty_from_yield(store.offsets, store.t, store.cf, store.freq, ok, v["ytm"][ok])
    add(
        "yield_price_roundtrip",
        "price(ytm) reproduces the dirty price (|err| <= 1e-9 x price)",
        int(np.sum(np.abs(repriced - dirty) > 1e-9 * np.maximum(dirty, 1.0))),
    )
    add("positive_price", "dirty price > 0", int(np.sum(~(dirty > 0))))
    add("positive_convexity", "convexity > 0 (price-yield curve is convex)", int(np.sum(~(v["convexity"][ok] > 0))))
    t_last = np.array([store.bonds[i].t[-1] / store.bonds[i].frequency for i in ok])
    mac = v["macaulay_duration"][ok]
    add(
        "duration_bounds",
        "0 <= Macaulay duration <= final cash-flow time",
        int(np.sum(~((mac >= 0) & (mac <= t_last + 1e-9)))),
    )
    add("ytw_le_ytm", "yield-to-worst <= yield-to-maturity", int(np.sum(v["ytw"][ok] > v["ytm"][ok] + 1e-12)))
    mod = v["modified_duration"][ok]
    y = v["ytm"][ok]
    freq = store.freq[ok]
    add(
        "mod_mac_relation",
        "D_mod == D_mac / (1 + y/f)",
        int(np.sum(np.abs(mod - mac / (1 + y / freq)) > 1e-9 * np.maximum(1.0, mac))),
    )
    finite = ("clean", "dirty", "ytm", "modified_duration", "convexity", "dv01")
    bad_finite = sum(int(np.sum(~np.isfinite(v[c][ok]))) for c in finite)
    add("finite_outputs", "all core analytics finite for priced rows", bad_finite)
    return checks
