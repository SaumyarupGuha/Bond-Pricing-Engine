"""Market convention enumerations and tolerant parsers for term-sheet strings."""

from __future__ import annotations

import re
from enum import Enum

from .errors import UnsupportedConvention


class DayCount(str, Enum):
    """Supported day-count conventions (ISDA 2006 / ICMA Rule 251 naming)."""

    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT-ISDA"
    ACT_ACT_ICMA = "ACT/ACT-ICMA"
    THIRTY_360 = "30/360"  # 30/360 Bond Basis (ISDA 4.16(f))
    THIRTY_E_360 = "30E/360"  # Eurobond basis (ISDA 4.16(g))
    THIRTY_E_360_ISDA = "30E/360-ISDA"  # ISDA 4.16(h)

    @property
    def is_thirty_360(self) -> bool:
        return self in (DayCount.THIRTY_360, DayCount.THIRTY_E_360, DayCount.THIRTY_E_360_ISDA)


class BusinessDayConvention(str, Enum):
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"
    UNADJUSTED = "UNADJUSTED"


VALID_FREQUENCIES = (1, 2, 4, 12)


def _norm(text: str) -> str:
    return re.sub(r"[\s_()\-]", "", text.strip().upper())


_DAY_COUNT_ALIASES: dict[str, DayCount] = {}
for _dc, _aliases in {
    DayCount.ACT_360: ["ACT/360", "ACTUAL/360", "A/360", "ACT360"],
    DayCount.ACT_365F: ["ACT/365F", "ACT/365FIXED", "ACTUAL/365FIXED", "ACTUAL/365F", "A/365F"],
    DayCount.ACT_ACT_ISDA: ["ACT/ACTISDA", "ACTUAL/ACTUALISDA", "ACT/ACT-ISDA"],
    DayCount.ACT_ACT_ICMA: ["ACT/ACTICMA", "ACTUAL/ACTUALICMA", "ACT/ACTISMA", "ACTUAL/ACTUALISMA", "ACT/ACT-ICMA"],
    DayCount.THIRTY_360: ["30/360", "30/360BONDBASIS", "BONDBASIS"],
    DayCount.THIRTY_E_360: ["30E/360", "EUROBONDBASIS", "30/360ICMA", "30/360EUROPEAN"],
    DayCount.THIRTY_E_360_ISDA: ["30E/360ISDA", "30E/360-ISDA", "GERMAN"],
}.items():
    for _alias in _aliases:
        _DAY_COUNT_ALIASES[_norm(_alias)] = _dc

_BDC_ALIASES: dict[str, BusinessDayConvention] = {}
for _bdc, _aliases in {
    BusinessDayConvention.FOLLOWING: ["F", "FOLLOWING", "FOL"],
    BusinessDayConvention.MODIFIED_FOLLOWING: ["MF", "MODIFIEDFOLLOWING", "MODFOL"],
    BusinessDayConvention.PRECEDING: ["P", "PRECEDING", "PREV"],
    BusinessDayConvention.MODIFIED_PRECEDING: ["MP", "MODIFIEDPRECEDING"],
    BusinessDayConvention.UNADJUSTED: ["U", "UNADJUSTED", "NONE"],
}.items():
    for _alias in _aliases:
        _BDC_ALIASES[_norm(_alias)] = _bdc


def parse_day_count(value: str | DayCount) -> DayCount:
    """Parse a day-count label.  Ambiguous labels (``ACT/ACT``, ``ACT/365``) are
    rejected on purpose: guessing a convention silently misprices bonds."""
    if isinstance(value, DayCount):
        return value
    try:
        return _DAY_COUNT_ALIASES[_norm(str(value))]
    except KeyError:
        raise UnsupportedConvention(f"unsupported day count: {value!r}") from None


def parse_bdc(value: str | BusinessDayConvention) -> BusinessDayConvention:
    if isinstance(value, BusinessDayConvention):
        return value
    try:
        return _BDC_ALIASES[_norm(str(value))]
    except KeyError:
        raise UnsupportedConvention(f"unsupported business-day convention: {value!r}") from None


def parse_frequency(value: int | str) -> int:
    text = str(value).strip().upper()
    named = {"ANNUAL": 1, "SEMIANNUAL": 2, "SEMI-ANNUAL": 2, "QUARTERLY": 4, "MONTHLY": 12}
    if text in named:
        return named[text]
    try:
        freq = int(float(text))
    except (ValueError, OverflowError):
        raise UnsupportedConvention(f"unsupported coupon frequency: {value!r}") from None
    if freq not in VALID_FREQUENCIES or float(text) != freq:
        raise UnsupportedConvention(f"coupon frequency must be one of {VALID_FREQUENCIES}, got {value!r}")
    return freq
