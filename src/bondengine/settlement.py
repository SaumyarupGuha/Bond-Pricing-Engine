"""Trade settlement amounts in exact decimal arithmetic.

Analytics run in float64 (fast, deterministic, ~16 significant digits).  Money
that actually changes hands must follow explicit rounding rules, so the final
consideration is computed with ``decimal.Decimal``:

    principal  = face x clean / 100      rounded to the currency unit
    accrued    = face x accrued / 100    rounded to the currency unit
    total      = principal + accrued      (exact decimal sum, no float error)
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

from .errors import SettlementError


@dataclass(frozen=True, slots=True)
class TradeSettlement:
    face_amount: Decimal
    clean_price: Decimal  # as quoted, rounded to price precision
    principal: Decimal
    accrued_interest: Decimal
    total: Decimal


def _dec(x: object, name: str) -> Decimal:
    try:
        d = Decimal(repr(x)) if isinstance(x, float) else Decimal(str(x))
    except InvalidOperation:
        raise SettlementError(f"{name}: not a number: {x!r}") from None
    if not d.is_finite():
        raise SettlementError(f"{name}: must be finite")
    return d


def trade_settlement(
    face_amount: object,
    clean_price: object,
    accrued_per100: object,
    *,
    price_decimals: int = 4,
    amount_decimals: int = 2,
) -> TradeSettlement:
    face = _dec(face_amount, "face_amount")
    if face <= 0:
        raise SettlementError("face_amount must be positive")
    clean = _dec(clean_price, "clean_price").quantize(Decimal(1).scaleb(-price_decimals), ROUND_HALF_UP)
    if clean <= 0:
        raise SettlementError("clean_price must be positive")
    accrued = _dec(accrued_per100, "accrued_per100")
    unit = Decimal(1).scaleb(-amount_decimals)
    principal = (face * clean / 100).quantize(unit, ROUND_HALF_UP)
    accrued_amt = (face * accrued / 100).quantize(unit, ROUND_HALF_UP)
    return TradeSettlement(face, clean, principal, accrued_amt, principal + accrued_amt)
