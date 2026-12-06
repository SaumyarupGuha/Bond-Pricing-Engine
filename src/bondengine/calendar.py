"""Business-day calendars.

WHY THIS EXISTS: coupons are *scheduled* on fixed dates (e.g. 15 Jan / 15 Jul)
but money can only move on business days.  A calendar answers "is this a
business day?" and rolls dates using a business-day convention:

* FOLLOWING            -> next business day
* MODIFIED_FOLLOWING   -> next business day unless that crosses into a new
                          month, then previous business day
* PRECEDING            -> previous business day
* MODIFIED_PRECEDING   -> previous unless that crosses month start, then next
* UNADJUSTED           -> leave the date alone

Holidays are DATA (JSON files under ``bondengine/data/calendars``), not code,
so a new market is added without touching the engine.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, timedelta
from importlib import resources
from pathlib import Path

from .conventions import BusinessDayConvention as BDC
from .errors import UnsupportedConvention

_ONE_DAY = timedelta(days=1)
_FIXED_RULE_YEARS = range(1900, 2201)


@dataclass(frozen=True, slots=True)
class HolidayCalendar:
    name: str
    weekend: frozenset[int]  # date.weekday() values: Mon=0 ... Sun=6
    holidays: frozenset[date]

    def is_business_day(self, d: date) -> bool:
        return d.weekday() not in self.weekend and d not in self.holidays

    def adjust(self, d: date, convention: BDC) -> date:
        if convention is BDC.UNADJUSTED or (d.weekday() not in self.weekend and d not in self.holidays):
            return d
        if convention is BDC.FOLLOWING:
            return self._roll(d, +1)
        if convention is BDC.PRECEDING:
            return self._roll(d, -1)
        if convention is BDC.MODIFIED_FOLLOWING:
            out = self._roll(d, +1)
            return out if out.month == d.month else self._roll(d, -1)
        if convention is BDC.MODIFIED_PRECEDING:
            out = self._roll(d, -1)
            return out if out.month == d.month else self._roll(d, +1)
        raise UnsupportedConvention(f"unknown business-day convention {convention}")  # pragma: no cover

    def advance(self, d: date, business_days: int) -> date:
        """Move forward ``business_days`` business days (T+n settlement).
        T+0 on a holiday rolls to the next business day."""
        if business_days < 0:
            raise ValueError("business_days must be >= 0")
        if business_days == 0:
            return self.adjust(d, BDC.FOLLOWING)
        out = d
        for _ in range(business_days):
            out = self._roll(out + _ONE_DAY, +1)
        return out

    def _roll(self, d: date, step: int) -> date:
        delta = _ONE_DAY if step > 0 else -_ONE_DAY
        # Construction forbids an all-weekend calendar; the 366-step cap turns a
        # pathological holiday file into a typed error instead of a hang.
        for _ in range(366):
            if self.is_business_day(d):
                return d
            d += delta
        raise UnsupportedConvention(f"calendar {self.name} has no business day near {d}")


def calendar_from_mapping(data: dict) -> HolidayCalendar:
    name = str(data["name"]).upper()
    weekend = frozenset(int(x) for x in data.get("weekend", [5, 6]))
    if not weekend <= set(range(7)) or len(weekend) >= 7:
        raise UnsupportedConvention(f"calendar {name}: invalid weekend {sorted(weekend)}")
    hols: set[date] = {date.fromisoformat(h) for h in data.get("holidays", [])}
    for mmdd in data.get("fixed_annual", []):
        month, day = (int(x) for x in mmdd.split("-"))
        for year in _FIXED_RULE_YEARS:
            hols.add(date(year, month, day))
    return HolidayCalendar(name=name, weekend=weekend, holidays=frozenset(hols))


def _builtin() -> dict[str, HolidayCalendar]:
    cals = {
        "NULL": HolidayCalendar("NULL", frozenset(), frozenset()),
        "WEEKENDS": HolidayCalendar("WEEKENDS", frozenset({5, 6}), frozenset()),
    }
    for entry in resources.files("bondengine.data.calendars").iterdir():
        if entry.name.endswith(".json"):
            cal = calendar_from_mapping(json.loads(entry.read_text(encoding="utf-8")))
            cals[cal.name] = cal
    return cals


_CALENDARS: dict[str, HolidayCalendar] = _builtin()


def get_calendar(name: str) -> HolidayCalendar:
    try:
        return _CALENDARS[name.strip().upper()]
    except KeyError:
        raise UnsupportedConvention(f"unknown calendar {name!r}; known: {sorted(_CALENDARS)}") from None


def register_calendar_file(path: str | Path) -> HolidayCalendar:
    """Load an extra calendar JSON (e.g. an official exchange holiday list)."""
    cal = calendar_from_mapping(json.loads(Path(path).read_text(encoding="utf-8")))
    _CALENDARS[cal.name] = cal
    return cal


def known_calendars() -> list[str]:
    return sorted(_CALENDARS)
