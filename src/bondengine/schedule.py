"""Coupon schedule generation.

HOW BOND SCHEDULES WORK
-----------------------
A 6-monthly bond maturing 15-Jul-2030 pays on 15-Jan / 15-Jul.  The market
standard is to generate those dates BACKWARD from maturity, so maturity is
always on-cycle and any irregularity (a "stub") lands at the front.

Each period carries two kinds of dates:

* accrual dates (``acc_start``/``acc_end``) - UNADJUSTED; they define how much
  interest is earned.
* ``pay_date`` - the accrual end rolled to a business day; when cash moves.

Mixing these up is a classic pricing bug, so they are kept separate.

Stubs:  if the issue date is not on-cycle, the first period is shorter (short
stub) or, with an explicit ``first_coupon_date``, possibly longer (long stub)
than a regular period.  ``penultimate_coupon_date`` creates a back stub.
Each period gets a *reference period* - the regular coupon period it is
measured against - which ACT/ACT ICMA needs for stubs.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from .calendar import get_calendar
from .dates import add_months, is_end_of_month
from .errors import InvalidTermSheet
from .termsheet import MAX_TENOR_YEARS, BondSpec

_MAX_PERIODS = MAX_TENOR_YEARS * 12 + 2


@dataclass(frozen=True, slots=True)
class Period:
    acc_start: date
    acc_end: date
    pay_date: date
    ref_start: date
    ref_end: date
    regular: bool


def _roll(anchor: date, k: int, months: int, eom: bool) -> date:
    """k-th on-cycle date from anchor; always computed FROM THE ANCHOR (not
    iteratively) so month-end clamping never drifts (31 Aug -> 28 Feb -> 28 Aug)."""
    return add_months(anchor, k * months, eom=eom)


def _schedule_dates(spec: BondSpec) -> tuple[list[date], bool, bool]:
    """Return ascending accrual dates plus (front_regular, back_regular)."""
    m = spec.tenor_months
    issue, mat = spec.issue_date, spec.maturity_date
    first, pen = spec.first_coupon_date, spec.penultimate_coupon_date

    if pen is None:
        # ---- backward from maturity (market default)
        eom = spec.end_of_month and is_end_of_month(mat)
        desc: list[date] = []
        k = 0
        while True:
            if k > _MAX_PERIODS:
                raise InvalidTermSheet(f"{spec.bond_id}: schedule exceeds {_MAX_PERIODS} periods")
            d = _roll(mat, -k, m, eom)
            if first is not None:
                if d < first:
                    raise InvalidTermSheet(
                        f"{spec.bond_id}: first_coupon_date {first} is not on the maturity coupon cycle"
                    )
                desc.append(d)
                if d == first:
                    k += 1
                    break
            else:
                if d <= issue:
                    break
                desc.append(d)
            k += 1
        front_regular = _roll(mat, -k, m, eom) == issue
        return [issue, *reversed(desc)], front_regular, True

    # ---- forward from issue / first coupon up to the penultimate date
    anchor = first if first is not None else issue
    eom = spec.end_of_month and is_end_of_month(anchor)
    asc: list[date] = [issue] if first is not None else []
    k = 0
    while True:
        if k > _MAX_PERIODS:
            raise InvalidTermSheet(f"{spec.bond_id}: schedule exceeds {_MAX_PERIODS} periods")
        d = _roll(anchor, k, m, eom)
        if d > pen:
            raise InvalidTermSheet(
                f"{spec.bond_id}: penultimate_coupon_date {pen} is not on the coupon cycle of {anchor}"
            )
        asc.append(d)
        if d == pen:
            break
        k += 1
    asc.append(mat)
    front_regular = first is None or _roll(anchor, -1, m, eom) == issue
    back_regular = _roll(anchor, k + 1, m, eom) == mat
    return asc, front_regular, back_regular


def generate_schedule(spec: BondSpec) -> tuple[Period, ...]:
    dates, front_regular, back_regular = _schedule_dates(spec)
    adjust = get_calendar(spec.calendar).adjust
    bdc = spec.business_day_convention
    m = spec.tenor_months
    eom = spec.end_of_month
    last = len(dates) - 2
    periods: list[Period] = []
    append = periods.append
    prev_pay: date | None = None
    for i in range(last + 1):
        start, end = dates[i], dates[i + 1]
        if i == 0 and not front_regular:
            # notional regular period ending on this period's end date
            ref_start, ref_end, regular = add_months(end, -m, eom=eom and is_end_of_month(end)), end, False
        elif i == last and not back_regular:
            ref_start, ref_end, regular = start, add_months(start, m, eom=eom and is_end_of_month(start)), False
        else:
            ref_start, ref_end, regular = start, end, True
        pay = adjust(end, bdc)
        if prev_pay is not None and not pay > prev_pay:
            raise InvalidTermSheet(f"{spec.bond_id}: payment dates collapse after business-day adjustment")
        prev_pay = pay
        append(Period(start, end, pay, ref_start, ref_end, regular))
    return tuple(periods)
