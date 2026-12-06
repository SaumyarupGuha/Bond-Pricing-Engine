"""Turn a schedule into cash flows (all amounts per 100 of ORIGINAL face).

coupon_k    = notional_k x coupon_rate x yf(acc_start, acc_end, ref period)
principal_k = amortization payments on their dates; at maturity the remaining
              notional x redemption_pct / 100.

For regular periods under ACT/ACT ICMA or 30/360 the year fraction is exactly
1/frequency, so a 7% semi-annual bond pays 3.5 per 100 (to float precision -
0.07 itself has no exact binary representation).  Under ACT/365F
the coupon varies with the actual number of days (as QuantLib also models it).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from .daycount import get_day_counter
from .errors import InvalidTermSheet
from .schedule import Period, generate_schedule
from .termsheet import BondSpec


@dataclass(frozen=True, slots=True)
class CashFlow:
    period: Period
    notional: float  # outstanding during the period, per 100 original face
    accrual_fraction: float  # year fraction of the period under the accrual day count
    coupon: float
    principal: float

    @property
    def amount(self) -> float:
        return self.coupon + self.principal


def build_cashflows(spec: BondSpec) -> tuple[CashFlow, ...]:
    periods = generate_schedule(spec)
    coupon_dates = {p.acc_end for p in periods[:-1]}
    for d, _ in spec.amortization:
        if d not in coupon_dates:
            raise InvalidTermSheet(f"{spec.bond_id}: amortization date {d} is not a coupon date")
    for d, _ in spec.call_schedule:
        if d not in coupon_dates:
            raise InvalidTermSheet(f"{spec.bond_id}: call date {d} is not a coupon date")

    amort = {d: 100.0 * frac for d, frac in spec.amortization}
    year_fraction = get_day_counter(spec.day_count).year_fraction
    rate, mat = spec.coupon_rate, spec.maturity_date
    notional = 100.0
    flows: list[CashFlow] = []
    last = len(periods) - 1
    for i, p in enumerate(periods):
        yf = year_fraction(p.acc_start, p.acc_end, p.ref_start, p.ref_end, mat)
        coupon = notional * rate * yf
        if i == last:
            principal = notional * spec.redemption_pct / 100.0
        else:
            principal = amort.get(p.acc_end, 0.0)
        flows.append(CashFlow(p, notional, yf, coupon, principal))
        notional -= principal if i != last else 0.0
    return tuple(flows)


def outstanding_after(flows: tuple[CashFlow, ...], d: date) -> float:
    """Notional outstanding (per 100 original) for the period accruing at ``d``."""
    for cf in flows:
        if cf.period.acc_end > d:
            return cf.notional
    return 0.0
