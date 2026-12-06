"""Day-count conventions (Strategy pattern + registry).

Each convention implements ``year_fraction(d1, d2, ref_start, ref_end,
termination)``.  The reference period is required for ACT/ACT ICMA, where the
year fraction of a (possibly irregular) period is measured against notional
regular coupon periods (ICMA Rule 251).  The ICMA algorithm follows the
well-known QuantLib formulation so results are bit-comparable in parity tests.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from datetime import date

from .conventions import DayCount
from .dates import add_months, days_in_month, is_end_of_month, is_leap


class DayCounter(ABC):
    convention: DayCount

    @abstractmethod
    def day_count(self, d1: date, d2: date, termination: date | None = None) -> int:
        """Number of days in [d1, d2) under the convention."""

    @abstractmethod
    def year_fraction(
        self,
        d1: date,
        d2: date,
        ref_start: date | None = None,
        ref_end: date | None = None,
        termination: date | None = None,
    ) -> float:
        """Year fraction between d1 and d2."""

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return f"{type(self).__name__}({self.convention.value})"


class _ActualFixed(DayCounter):
    denominator: float

    def day_count(self, d1: date, d2: date, termination: date | None = None) -> int:
        return (d2 - d1).days

    def year_fraction(self, d1, d2, ref_start=None, ref_end=None, termination=None) -> float:
        return (d2 - d1).days / self.denominator


class Act360(_ActualFixed):
    convention = DayCount.ACT_360
    denominator = 360.0


class Act365Fixed(_ActualFixed):
    convention = DayCount.ACT_365F
    denominator = 365.0


class ActActISDA(DayCounter):
    """Days in leap years over 366 plus days in non-leap years over 365."""

    convention = DayCount.ACT_ACT_ISDA

    def day_count(self, d1: date, d2: date, termination: date | None = None) -> int:
        return (d2 - d1).days

    def year_fraction(self, d1, d2, ref_start=None, ref_end=None, termination=None) -> float:
        if d1 == d2:
            return 0.0
        if d1 > d2:
            return -self.year_fraction(d2, d1)
        y1, y2 = d1.year, d2.year
        dib1 = 366.0 if is_leap(y1) else 365.0
        dib2 = 366.0 if is_leap(y2) else 365.0
        total = float(y2 - y1 - 1)
        total += (date(y1 + 1, 1, 1) - d1).days / dib1
        total += (d2 - date(y2, 1, 1)).days / dib2
        return total


class ActActICMA(DayCounter):
    """ACT/ACT ICMA with notional reference periods for stubs."""

    convention = DayCount.ACT_ACT_ICMA

    def day_count(self, d1: date, d2: date, termination: date | None = None) -> int:
        return (d2 - d1).days

    def year_fraction(self, d1, d2, ref_start=None, ref_end=None, termination=None) -> float:
        if d1 == d2:
            return 0.0
        if d1 > d2:
            return -self.year_fraction(d2, d1, ref_start, ref_end)
        rs = ref_start if ref_start is not None else d1
        re_ = ref_end if ref_end is not None else d2
        if not re_ > rs:
            raise ValueError(f"invalid ICMA reference period [{rs}, {re_}] for [{d1}, {d2}]")
        months = int(math.floor(12.0 * (re_ - rs).days / 365.0 + 0.5))
        if months == 0:
            rs = d1
            re_ = add_months(d1, 12)
            months = 12
        period = months / 12.0
        if d1 >= re_:
            # d1 sits in a LATER notional period of a long final stub (e.g. a
            # settlement date two years into a three-year last coupon).  Roll the
            # reference period forward, in whole notional periods measured from
            # the original reference end, until it contains d1.  (QuantLib's
            # formulation simply rejects this case.)
            anchor, i = re_, 0
            while add_months(anchor, months * (i + 1)) <= d1:
                i += 1
            rs, re_ = add_months(anchor, months * i), add_months(anchor, months * (i + 1))

        if d2 <= re_:
            if d1 >= rs:
                # regular or short period fully inside one reference period
                return period * (d2 - d1).days / (re_ - rs).days
            # long first period: d1 < rs < re_, d2 <= re_
            previous_ref = add_months(rs, -months)
            if d2 > rs:
                return self.year_fraction(d1, rs, previous_ref, rs) + self.year_fraction(rs, d2, rs, re_)
            return self.year_fraction(d1, d2, previous_ref, rs)

        # long final period: rs <= d1 < re_ < d2
        if rs > d1:
            raise ValueError(f"invalid ICMA dates: {d1} < {rs} < {re_} < {d2}")
        total = self.year_fraction(d1, re_, rs, re_)
        i = 0
        while True:
            new_start = add_months(re_, months * i)
            new_end = add_months(re_, months * (i + 1))
            if d2 < new_end:
                break
            total += period
            i += 1
        return total + self.year_fraction(new_start, d2, new_start, new_end)


class _Thirty360Base(DayCounter):
    def year_fraction(self, d1, d2, ref_start=None, ref_end=None, termination=None) -> float:
        return self.day_count(d1, d2, termination) / 360.0

    @staticmethod
    def _raw(d1: date, dd1: int, d2: date, dd2: int) -> int:
        return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)


class Thirty360BondBasis(_Thirty360Base):
    """ISDA 2006 4.16(f): D1=31→30; D2=31→30 only if D1 (adjusted) is 30."""

    convention = DayCount.THIRTY_360

    def day_count(self, d1: date, d2: date, termination: date | None = None) -> int:
        dd1, dd2 = d1.day, d2.day
        if dd1 == 31:
            dd1 = 30
        if dd2 == 31 and dd1 >= 30:
            dd2 = 30
        return self._raw(d1, dd1, d2, dd2)


class Thirty360European(_Thirty360Base):
    """ISDA 2006 4.16(g) (Eurobond basis): any 31 becomes 30."""

    convention = DayCount.THIRTY_E_360

    def day_count(self, d1: date, d2: date, termination: date | None = None) -> int:
        dd1, dd2 = min(d1.day, 30), min(d2.day, 30)
        return self._raw(d1, dd1, d2, dd2)


class Thirty360ISDA(_Thirty360Base):
    """ISDA 2006 4.16(h): month-ends become 30, except D2 when it is the
    termination date falling on the last day of February."""

    convention = DayCount.THIRTY_E_360_ISDA

    def day_count(self, d1: date, d2: date, termination: date | None = None) -> int:
        dd1, dd2 = d1.day, d2.day
        if is_end_of_month(d1):
            dd1 = 30
        if is_end_of_month(d2) and not (d2.month == 2 and termination is not None and d2 == termination):
            dd2 = 30
        return self._raw(d1, dd1, d2, dd2)


_REGISTRY: dict[DayCount, DayCounter] = {
    c.convention: c
    for c in (
        Act360(),
        Act365Fixed(),
        ActActISDA(),
        ActActICMA(),
        Thirty360BondBasis(),
        Thirty360European(),
        Thirty360ISDA(),
    )
}

assert set(_REGISTRY) == set(DayCount), "every DayCount enum member needs a strategy"


def get_day_counter(convention: DayCount) -> DayCounter:
    return _REGISTRY[convention]


def year_fraction(
    convention: DayCount,
    d1: date,
    d2: date,
    ref_start: date | None = None,
    ref_end: date | None = None,
    termination: date | None = None,
) -> float:
    return _REGISTRY[convention].year_fraction(d1, d2, ref_start, ref_end, termination)


__all__ = [
    "DayCounter",
    "get_day_counter",
    "year_fraction",
    "days_in_month",
]
