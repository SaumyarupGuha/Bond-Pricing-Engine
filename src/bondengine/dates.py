"""Calendar-arithmetic primitives shared by the schedule and day-count code.

These run hundreds of thousands of times while compiling a large universe, so
they avoid the (slow, enum-heavy) stdlib ``calendar`` helpers.
"""

from __future__ import annotations

from datetime import date, datetime

_DAYS_IN_MONTH = (0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def is_leap(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def days_in_month(year: int, month: int) -> int:
    if month == 2 and is_leap(year):
        return 29
    return _DAYS_IN_MONTH[month]


def is_end_of_month(d: date) -> bool:
    return d.day == days_in_month(d.year, d.month)


def end_of_month(d: date) -> date:
    return date(d.year, d.month, days_in_month(d.year, d.month))


def add_months(d: date, months: int, *, eom: bool = False) -> date:
    """Shift ``d`` by a whole number of months.

    The day is clamped to the target month's length (31 Aug + 6M = 28/29 Feb).
    With ``eom=True`` *and* ``d`` itself the last day of its month, the result is
    pinned to the last day of the target month (the end-of-month roll rule).
    """
    total = d.year * 12 + (d.month - 1) + months
    year, month0 = divmod(total, 12)
    month = month0 + 1
    if not 1 <= year <= 9999:
        raise OverflowError(f"date out of range: {d} + {months}M")
    dim = days_in_month(year, month)
    if eom and d.day == days_in_month(d.year, d.month):
        return date(year, month, dim)
    day = d.day
    return date(year, month, day if day <= dim else dim)


def parse_date(value: str | date) -> date:
    if isinstance(value, datetime):  # a datetime IS a date subclass; never let one leak into date maths
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value).strip())
