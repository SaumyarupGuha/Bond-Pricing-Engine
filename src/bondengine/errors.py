"""Typed error hierarchy.

Every failure the engine can produce maps to a stable, machine-readable ``code``.
Batch pipelines never crash on a bad input: they record the code against the
offending row and carry on (invariant I13: inputs = priced + rejected).
"""

from __future__ import annotations


class BondEngineError(Exception):
    """Base class for all engine errors."""

    code: str = "ENGINE_ERROR"

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code
        self.message = message

    def __str__(self) -> str:  # pragma: no cover - trivial
        return f"[{self.code}] {self.message}"


class InvalidTermSheet(BondEngineError):
    code = "INVALID_TERM_SHEET"


class UnsupportedConvention(BondEngineError):
    code = "UNSUPPORTED_CONVENTION"


class SettlementError(BondEngineError):
    code = "INVALID_SETTLEMENT"


class SolverError(BondEngineError):
    code = "SOLVER_FAILURE"


class MarketDataError(BondEngineError):
    code = "INVALID_MARKET_DATA"


class CurveError(BondEngineError):
    code = "CURVE_ERROR"


class DemandModelError(BondEngineError):
    code = "DEMAND_MODEL_ERROR"


class AuctionError(BondEngineError):
    code = "AUCTION_ERROR"
