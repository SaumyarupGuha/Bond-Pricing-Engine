"""Single-bond analytics API (thin, readable wrapper over the kernels).

Glossary (all prices per 100 of outstanding face):
* dirty price  - what the buyer actually pays: PV of all remaining cash flows.
* accrued      - coupon interest earned by the seller since the last coupon.
* clean price  - dirty - accrued; the number quoted on screens (it does not
                 jump on coupon dates).
* yield (YTM)  - the single discount rate y (compounded f times a year) that
                 makes PV(cash flows) == dirty price.
* Macaulay duration - PV-weighted average time to the cash flows (years).
* modified duration - -dP/dy / P: % price change per unit yield change.
* DV01         - price change for a 1 basis-point (0.01%) yield move.
* convexity    - d2P/dy2 / P: curvature; why price gains exceed losses.
* yield elasticity - (dP/P)/(dy/y) = -D_mod * y: % price change per 1% (relative)
                 change in yield.
* yield-to-worst - for callable bonds, the lowest yield over every date the
                 issuer could redeem (calls) and final maturity.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date

from . import kernels as K
from .compiler import CompiledBond
from .errors import SolverError


@dataclass(frozen=True, slots=True)
class BondAnalytics:
    bond_id: str
    settlement: date
    clean: float
    dirty: float
    accrued: float
    ytm: float
    ytw: float
    ytw_date: date
    modified_duration: float
    macaulay_duration: float
    convexity: float
    dv01: float
    yield_elasticity: float
    solver_iterations: int

    def to_dict(self) -> dict:
        out = asdict(self)
        out["settlement"] = self.settlement.isoformat()
        out["ytw_date"] = self.ytw_date.isoformat()
        return out


def dirty_from_yield(cb: CompiledBond, y: float) -> float:
    return float(K.dirty_from_yield(cb.t, cb.cf, float(cb.frequency), float(y)))


def clean_from_yield(cb: CompiledBond, y: float) -> float:
    return dirty_from_yield(cb, y) - cb.accrued


def yield_from_dirty(cb: CompiledBond, dirty: float, guess: float | None = None) -> tuple[float, int]:
    g = cb.spec.coupon_rate if guess is None else guess
    y, iters, status = K.solve_yield(cb.t, cb.cf, float(cb.frequency), float(dirty), float(g))
    if status != K.STATUS_OK:
        raise SolverError(
            f"{cb.spec.bond_id}: cannot solve yield for dirty price {dirty!r} ({K.STATUS_NAMES[int(status)]})",
            code=K.STATUS_NAMES[int(status)],
        )
    return float(y), int(iters)


def yield_from_clean(cb: CompiledBond, clean: float, guess: float | None = None) -> float:
    return yield_from_dirty(cb, clean + cb.accrued, guess)[0]


def yield_to_worst(cb: CompiledBond, dirty: float, ytm: float | None = None) -> tuple[float, date]:
    """Minimum yield across maturity and every remaining call date.

    Pass ``ytm`` when it is already known so the maturity leg is not re-solved
    (re-solving would perturb it in the last bits)."""
    best_y = yield_from_dirty(cb, dirty)[0] if ytm is None else float(ytm)
    best_d = cb.spec.maturity_date
    f = float(cb.frequency)
    for w in cb.calls:
        y, _, status = K.solve_yield(w.t, w.cf, f, float(dirty), best_y)
        if status == K.STATUS_OK and y < best_y:
            best_y, best_d = float(y), w.redemption_date
    return best_y, best_d


def price_to_worst(cb: CompiledBond, y: float) -> tuple[float, date]:
    """Lowest dirty price across workouts at a given yield (issuer calls when it hurts the holder)."""
    f = float(cb.frequency)
    best_p, best_d = dirty_from_yield(cb, y), cb.spec.maturity_date
    for w in cb.calls:
        p = float(K.dirty_from_yield(w.t, w.cf, f, float(y)))
        if p < best_p:
            best_p, best_d = p, w.redemption_date
    return best_p, best_d


def analytics_from_yield(cb: CompiledBond, y: float, iterations: int = 0) -> BondAnalytics:
    dirty, mod, mac, cvx, dv01 = K.risk_from_yield(cb.t, cb.cf, float(cb.frequency), float(y))
    if cb.calls:
        ytw, ytw_date = yield_to_worst(cb, dirty, y)
    else:
        ytw, ytw_date = float(y), cb.spec.maturity_date
    return BondAnalytics(
        bond_id=cb.spec.bond_id,
        settlement=cb.settlement,
        clean=float(dirty) - cb.accrued,
        dirty=float(dirty),
        accrued=cb.accrued,
        ytm=float(y),
        ytw=ytw,
        ytw_date=ytw_date,
        modified_duration=float(mod),
        macaulay_duration=float(mac),
        convexity=float(cvx),
        dv01=float(dv01),
        yield_elasticity=-float(mod) * float(y),
        solver_iterations=iterations,
    )


def analytics_from_clean(cb: CompiledBond, clean: float) -> BondAnalytics:
    y, iters = yield_from_dirty(cb, clean + cb.accrued)
    return analytics_from_yield(cb, y, iters)
