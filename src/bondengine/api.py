"""REST API (FastAPI).  Interactive docs at /docs once ``bondengine serve`` runs.

The API reuses the exact parsing + analytics code paths of the batch engine,
so there is one source of truth.  Every domain error maps to HTTP 422 with a
machine-readable ``code``.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, model_validator

from . import __version__
from .analytics import analytics_from_clean, analytics_from_yield
from .auction import Bid, clear_uniform_price
from .calendar import known_calendars
from .compiler import compile_bond, settlement_date
from .conventions import BusinessDayConvention, DayCount
from .curves import CurveInstrument, bootstrap
from .errors import BondEngineError
from .spreads import g_spread, key_rate_durations, z_spread
from .termsheet import termsheet_from_mapping


class CurvePoint(BaseModel):
    kind: str = "par"
    tenor: float
    rate: float
    frequency: int = 2


class AnalyticsRequest(BaseModel):
    term_sheet: dict[str, Any]
    trade_date: date
    settlement_date: date | None = None
    clean_price: float | None = None
    yield_: float | None = Field(default=None, alias="yield")
    curve: list[CurvePoint] | None = None
    include_cashflows: bool = True

    @model_validator(mode="after")
    def _one_quote(self) -> "AnalyticsRequest":
        if (self.clean_price is None) == (self.yield_ is None):
            raise ValueError("provide exactly one of clean_price or yield")
        return self


class BidIn(BaseModel):
    bidder: str
    yield_: float = Field(alias="yield")
    amount: int


class AuctionRequest(BaseModel):
    bids: list[BidIn]
    target: int


def create_app() -> FastAPI:
    app = FastAPI(title="Bond Pricing Engine", version=__version__)

    @app.exception_handler(BondEngineError)
    async def _domain_error(_: Request, exc: BondEngineError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"code": exc.code, "message": exc.message})

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__}

    @app.get("/v1/conventions")
    def conventions() -> dict:
        return {
            "day_counts": [d.value for d in DayCount],
            "business_day_conventions": [b.value for b in BusinessDayConvention],
            "calendars": known_calendars(),
            "frequencies": [1, 2, 4, 12],
        }

    @app.post("/v1/analytics")
    def analytics(req: AnalyticsRequest) -> dict:
        spec = termsheet_from_mapping(req.term_sheet)
        settle = req.settlement_date or settlement_date(spec, req.trade_date)
        cb = compile_bond(spec, settle)
        a = analytics_from_clean(cb, req.clean_price) if req.clean_price is not None else analytics_from_yield(
            cb, req.yield_
        )
        out: dict[str, Any] = {"bond_id": spec.bond_id, "spec_hash": spec.spec_hash, "analytics": a.to_dict()}
        if req.curve:
            curve = bootstrap("REQUEST", req.trade_date,
                              [CurveInstrument(p.kind, p.tenor, p.rate, p.frequency) for p in req.curve])
            z = z_spread(cb, curve, a.dirty)
            out["curve"] = {
                "z_spread": z,
                "g_spread": g_spread(cb, curve, a.ytm),
                "key_rate_durations": dict(zip((str(t) for t in curve.node_t), key_rate_durations(cb, curve, z).tolist())),
            }
        if req.include_cashflows:
            out["cashflows"] = [
                {
                    "accrual_start": f.period.acc_start.isoformat(),
                    "accrual_end": f.period.acc_end.isoformat(),
                    "payment_date": f.period.pay_date.isoformat(),
                    "regular": f.period.regular,
                    "coupon": f.coupon,
                    "principal": f.principal,
                    "discount_exponent_periods": float(t),
                    "amount_per_100_outstanding": float(c),
                }
                for f, t, c in zip(cb.flows, cb.t, cb.cf)
            ]
        return out

    @app.post("/v1/auction")
    def auction_endpoint(req: AuctionRequest) -> dict:
        res = clear_uniform_price([Bid(b.bidder, b.yield_, b.amount) for b in req.bids], req.target)
        return {
            "cutoff_yield": res.cutoff_yield,
            "total_allotted": res.total_allotted,
            "total_bid": res.total_bid,
            "pro_rata_fraction": res.pro_rata_fraction,
            "undersubscribed": res.undersubscribed,
            "allotments": [{"bidder": b.bidder, "allotted": a} for b, a in zip(req.bids, res.allotments)],
        }

    return app
