"""Term-sheet domain model.

A ``BondSpec`` is the immutable, validated description of ONE bond - everything
that is contractually fixed at issue.  It never contains market data (prices,
yields): that separation is what lets us compile a bond once and re-price it
cheaply on every market tick.

Validation happens at construction, so an invalid ``BondSpec`` cannot exist.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from datetime import date
from typing import Any

from .calendar import get_calendar
from .conventions import (
    VALID_FREQUENCIES,
    BusinessDayConvention,
    DayCount,
    parse_bdc,
    parse_day_count,
    parse_frequency,
)
from .dates import parse_date
from .errors import BondEngineError, InvalidTermSheet

MAX_TENOR_YEARS = 100


@dataclass(frozen=True, slots=True)
class BondSpec:
    bond_id: str
    issue_date: date
    maturity_date: date
    coupon_rate: float  # decimal: 0.0718 == 7.18%
    frequency: int  # coupons per year: 1, 2, 4, 12
    day_count: DayCount  # accrual convention (how coupons/accrued are measured)
    # Convention used to measure the fractional first period when discounting.
    # Defaults: 30/360 family -> same as accrual; otherwise ACT/ACT ICMA (the
    # ICMA/street yield convention).  Real term sheets state it separately.
    yield_day_count: DayCount | None = None
    business_day_convention: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    calendar: str = "WEEKENDS"
    settlement_lag: int = 1  # T+n business days
    redemption_pct: float = 100.0  # final redemption per 100 of outstanding face
    first_coupon_date: date | None = None  # creates a front stub if off-cycle with issue
    penultimate_coupon_date: date | None = None  # creates a back stub
    end_of_month: bool = False  # month-end roll rule for schedule generation
    ex_coupon_days: int = 0  # calendar days before payment when buyer loses the coupon
    amortization: tuple[tuple[date, float], ...] = ()  # (coupon date, fraction of original face)
    call_schedule: tuple[tuple[date, float], ...] = ()  # (coupon date, call price per 100)
    curve_id: str | None = None  # benchmark curve for Z-/G-spread

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        if self.yield_day_count is None:
            ydc = self.day_count if self.day_count.is_thirty_360 else DayCount.ACT_ACT_ICMA
            set_(self, "yield_day_count", ydc)
        if not isinstance(self.calendar, str):
            self._fail("calendar must be a string")
        set_(self, "calendar", self.calendar.strip().upper())
        for name in ("amortization", "call_schedule"):
            try:  # canonical order => equal specs hash equally
                set_(self, name, tuple(sorted(tuple(item) for item in getattr(self, name))))
            except TypeError:
                self._fail(f"{name} entries must be (date, value) pairs")
        self._validate()

    # ------------------------------------------------------------------ checks
    def _fail(self, msg: str) -> None:
        raise InvalidTermSheet(f"{self.bond_id or '<no id>'}: {msg}")

    def _validate(self) -> None:
        if not isinstance(self.bond_id, str) or not self.bond_id.strip() or len(self.bond_id) > 64:
            self._fail("bond_id must be a non-empty string of at most 64 chars")
        for name in ("issue_date", "maturity_date"):
            if not isinstance(getattr(self, name), date):
                self._fail(f"{name} must be a date")
        if self.maturity_date <= self.issue_date:
            self._fail("maturity_date must be after issue_date")
        if (self.maturity_date - self.issue_date).days > MAX_TENOR_YEARS * 366:
            self._fail(f"tenor exceeds {MAX_TENOR_YEARS} years")
        if not _finite(self.coupon_rate) or not 0.0 <= self.coupon_rate <= 1.0:
            self._fail("coupon_rate must be a decimal in [0, 1] (e.g. 0.0718)")
        if self.frequency not in VALID_FREQUENCIES:
            self._fail(f"frequency must be one of {VALID_FREQUENCIES}")
        if not isinstance(self.day_count, DayCount) or not isinstance(self.yield_day_count, DayCount):
            self._fail("day counts must be DayCount members")
        if not isinstance(self.business_day_convention, BusinessDayConvention):
            self._fail("business_day_convention must be a BusinessDayConvention")
        get_calendar(self.calendar)  # raises UnsupportedConvention when unknown
        if not isinstance(self.settlement_lag, int) or not 0 <= self.settlement_lag <= 10:
            self._fail("settlement_lag must be an integer in [0, 10]")
        if not _finite(self.redemption_pct) or not 0.0 < self.redemption_pct <= 200.0:
            self._fail("redemption_pct must be in (0, 200]")
        if not isinstance(self.ex_coupon_days, int) or not 0 <= self.ex_coupon_days <= 31:
            self._fail("ex_coupon_days must be an integer in [0, 31]")
        lo = self.issue_date
        if self.first_coupon_date is not None:
            if not lo < self.first_coupon_date < self.maturity_date:
                self._fail("first_coupon_date must lie strictly between issue and maturity")
            lo = self.first_coupon_date
        if self.penultimate_coupon_date is not None and not lo < self.penultimate_coupon_date < self.maturity_date:
            self._fail("penultimate_coupon_date must lie after issue/first coupon and before maturity")
        self._validate_dated_list(self.amortization, "amortization", 0.0, 1.0)
        if sum(f for _, f in self.amortization) >= 1.0 - 1e-12:
            self._fail("amortization fractions must sum to < 1 (the remainder redeems at maturity)")
        self._validate_dated_list(self.call_schedule, "call_schedule", 0.0, 200.0)
        if self.curve_id is not None and not str(self.curve_id).strip():
            self._fail("curve_id must be non-empty when given")

    def _validate_dated_list(self, items, name: str, lo: float, hi: float) -> None:
        seen: set[date] = set()
        for item in items:
            if len(item) != 2 or not isinstance(item[0], date):
                self._fail(f"{name} entries must be (date, value)")
            d, v = item
            if d in seen:
                self._fail(f"{name} has duplicate date {d}")
            seen.add(d)
            if not self.issue_date < d < self.maturity_date:
                self._fail(f"{name} date {d} must lie strictly between issue and maturity")
            if not _finite(v) or not lo < v <= hi:
                self._fail(f"{name} value {v} must be in ({lo}, {hi}]")

    # ------------------------------------------------------------- identity
    @property
    def tenor_months(self) -> int:
        return 12 // self.frequency

    def to_mapping(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, date):
                v = v.isoformat()
            elif isinstance(v, (DayCount, BusinessDayConvention)):
                v = v.value
            elif isinstance(v, tuple):
                v = [[d.isoformat(), float(x)] for d, x in v]
            out[f.name] = v
        return out

    @property
    def spec_hash(self) -> str:
        """Content hash: the cache key for compiled cash flows and the audit id."""
        payload = json.dumps(self.to_mapping(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


# ---------------------------------------------------------------- parsing
_REQUIRED = ("bond_id", "issue_date", "maturity_date", "coupon_rate", "frequency", "day_count")


def _blank(v: Any) -> bool:
    return v is None or (isinstance(v, str) and not v.strip())


def _parse_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    text = str(v).strip().lower()
    if text in ("1", "true", "yes", "y", "t"):
        return True
    if text in ("0", "false", "no", "n", "f", ""):
        return False
    raise InvalidTermSheet(f"invalid boolean {v!r}")


def _parse_float(v: Any, name: str) -> float:
    try:
        out = float(v)
    except (TypeError, ValueError):
        raise InvalidTermSheet(f"{name}: not a number: {v!r}") from None
    if not math.isfinite(out):
        raise InvalidTermSheet(f"{name}: must be finite, got {v!r}")
    return out


def _parse_int(v: Any, name: str) -> int:
    f = _parse_float(v, name)
    if f != int(f):
        raise InvalidTermSheet(f"{name}: must be an integer, got {v!r}")
    return int(f)


def _parse_dated_list(v: Any, name: str) -> tuple[tuple[date, float], ...]:
    """Accepts ``"2030-06-15:0.25;2031-06-15:0.25"`` or ``[["2030-06-15", 0.25], ...]``."""
    if _blank(v):
        return ()
    if isinstance(v, str):
        items = []
        for chunk in v.split(";"):
            if not chunk.strip():
                continue
            if ":" not in chunk:
                raise InvalidTermSheet(f"{name}: expected 'YYYY-MM-DD:value', got {chunk!r}")
            d, x = chunk.split(":", 1)
            items.append((d, x))
    else:
        items = list(v)
    out = []
    for item in items:
        try:
            d, x = item
            out.append((parse_date(d), _parse_float(x, name)))
        except (TypeError, ValueError) as exc:
            raise InvalidTermSheet(f"{name}: bad entry {item!r}: {exc}") from None
    return tuple(out)


def termsheet_from_mapping(row: Mapping[str, Any]) -> BondSpec:
    """Build a validated ``BondSpec`` from a CSV row / JSON object.

    Every failure surfaces as a typed ``BondEngineError`` (never a bare
    KeyError/ValueError) so batch loaders can record a reason code per row."""
    row = {str(k).strip().lower(): v for k, v in row.items() if k is not None}
    missing = [k for k in _REQUIRED if _blank(row.get(k))]
    if missing:
        raise InvalidTermSheet(f"{row.get('bond_id') or '<no id>'}: missing required fields {missing}")
    try:
        kwargs: dict[str, Any] = dict(
            bond_id=str(row["bond_id"]).strip(),
            issue_date=parse_date(row["issue_date"]),
            maturity_date=parse_date(row["maturity_date"]),
            coupon_rate=_parse_float(row["coupon_rate"], "coupon_rate"),
            frequency=parse_frequency(row["frequency"]),
            day_count=parse_day_count(row["day_count"]),
        )
        if not _blank(row.get("yield_day_count")):
            kwargs["yield_day_count"] = parse_day_count(row["yield_day_count"])
        bdc = row.get("business_day_convention", row.get("bdc"))
        if not _blank(bdc):
            kwargs["business_day_convention"] = parse_bdc(bdc)
        if not _blank(row.get("calendar")):
            kwargs["calendar"] = str(row["calendar"])
        if not _blank(row.get("settlement_lag")):
            kwargs["settlement_lag"] = _parse_int(row["settlement_lag"], "settlement_lag")
        if not _blank(row.get("redemption_pct")):
            kwargs["redemption_pct"] = _parse_float(row["redemption_pct"], "redemption_pct")
        for name in ("first_coupon_date", "penultimate_coupon_date"):
            if not _blank(row.get(name)):
                kwargs[name] = parse_date(row[name])
        if not _blank(row.get("end_of_month")):
            kwargs["end_of_month"] = _parse_bool(row["end_of_month"])
        if not _blank(row.get("ex_coupon_days")):
            kwargs["ex_coupon_days"] = _parse_int(row["ex_coupon_days"], "ex_coupon_days")
        kwargs["amortization"] = _parse_dated_list(row.get("amortization"), "amortization")
        kwargs["call_schedule"] = _parse_dated_list(row.get("call_schedule"), "call_schedule")
        if not _blank(row.get("curve_id")):
            kwargs["curve_id"] = str(row["curve_id"]).strip()
    except BondEngineError:
        raise
    except (TypeError, ValueError, OverflowError) as exc:
        raise InvalidTermSheet(f"{row.get('bond_id') or '<no id>'}: {exc}") from None
    return BondSpec(**kwargs)
