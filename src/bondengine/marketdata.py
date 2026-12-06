"""Market data: quotes, quality checks and immutable snapshots.

Garbage in, garbage out - so every quote passes quality gates before pricing:

  MALFORMED          unparsable / non-finite numbers           -> reject
  NON_POSITIVE_PRICE price <= 0                                -> reject
  PRICE_OUT_OF_BOUNDS price > 1000 per 100                     -> reject
  YIELD_OUT_OF_BOUNDS yield outside [-10%, 100%]               -> reject
  CROSSED            bid > ask (price) / bid yield < ask yield -> reject
  STALE              older than max_age                        -> reject
  FUTURE_TIMESTAMP   timestamp after the snapshot time         -> reject
  DUPLICATE          several quotes for one bond: keep latest  -> warn
  WIDE_SPREAD        bid/ask spread > 5% of mid                -> warn

A ``MarketSnapshot`` is IMMUTABLE and identified by a content hash
(``snapshot_id``).  Every pricing result records the snapshot it used, so any
number can be reproduced exactly later (auditability), and readers can never
observe a half-updated market (concurrency safety).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from types import MappingProxyType

from .curves import CurveInstrument, DiscountCurve, bootstrap
from .errors import BondEngineError, MarketDataError

QUOTE_TYPES = ("clean_price", "yield")
_YIELD_BOUNDS = (-0.10, 1.00)
_MAX_PRICE = 1000.0
_WIDE_SPREAD = 0.05
_FUTURE_TOLERANCE = timedelta(minutes=1)


def to_naive_utc(ts: datetime) -> datetime:
    if ts.tzinfo is not None:
        return ts.astimezone(timezone.utc).replace(tzinfo=None)
    return ts


@dataclass(frozen=True, slots=True)
class Quote:
    bond_id: str
    quote_type: str
    bid: float
    ask: float
    timestamp: datetime

    @property
    def mid(self) -> float:
        return 0.5 * (self.bid + self.ask)


@dataclass(frozen=True, slots=True)
class QualityIssue:
    subject: str
    code: str
    message: str
    severity: str  # "reject" | "warn"


def parse_quote(row: Mapping[str, object]) -> Quote:
    row = {str(k).strip().lower(): v for k, v in row.items() if k is not None}
    try:
        bond_id = str(row["bond_id"]).strip()
        qtype = str(row["quote_type"]).strip().lower()
        bid = float(row["bid"])  # type: ignore[arg-type]
        ask = float(row["ask"])  # type: ignore[arg-type]
        ts = to_naive_utc(datetime.fromisoformat(str(row["timestamp"]).strip()))
    except (KeyError, TypeError, ValueError) as exc:
        raise MarketDataError(f"malformed quote row {dict(row)!r}: {exc}", code="MALFORMED") from None
    if not bond_id:
        raise MarketDataError("quote without bond_id", code="MALFORMED")
    if qtype not in QUOTE_TYPES:
        raise MarketDataError(f"{bond_id}: quote_type must be one of {QUOTE_TYPES}", code="MALFORMED")
    return Quote(bond_id, qtype, bid, ask, ts)


def check_quote(q: Quote, as_of: datetime, max_age: timedelta) -> list[QualityIssue]:
    issues: list[QualityIssue] = []

    def bad(code: str, msg: str, severity: str = "reject") -> None:
        issues.append(QualityIssue(q.bond_id, code, msg, severity))

    if not (math.isfinite(q.bid) and math.isfinite(q.ask)):
        bad("MALFORMED", "bid/ask must be finite")
        return issues
    if q.quote_type == "clean_price":
        if q.bid <= 0 or q.ask <= 0:
            bad("NON_POSITIVE_PRICE", f"bid={q.bid} ask={q.ask}")
        elif q.bid > _MAX_PRICE or q.ask > _MAX_PRICE:
            bad("PRICE_OUT_OF_BOUNDS", f"bid={q.bid} ask={q.ask} exceed {_MAX_PRICE}")
        elif q.bid > q.ask:
            bad("CROSSED", f"bid price {q.bid} > ask price {q.ask}")
        elif (q.ask - q.bid) / q.mid > _WIDE_SPREAD:
            bad("WIDE_SPREAD", f"spread {(q.ask - q.bid) / q.mid:.2%} of mid", "warn")
    else:
        lo, hi = _YIELD_BOUNDS
        if not (lo <= q.bid <= hi and lo <= q.ask <= hi):
            bad("YIELD_OUT_OF_BOUNDS", f"bid={q.bid} ask={q.ask} outside [{lo}, {hi}]")
        elif q.bid < q.ask:
            bad("CROSSED", f"bid yield {q.bid} < ask yield {q.ask}")
    age = as_of - q.timestamp
    if age > max_age:
        bad("STALE", f"quote age {age} exceeds {max_age}")
    elif age < -_FUTURE_TOLERANCE:
        bad("FUTURE_TIMESTAMP", f"timestamp {q.timestamp} after snapshot time {as_of}")
    return issues


@dataclass(frozen=True)
class MarketSnapshot:
    as_of: datetime
    quotes: Mapping[str, Quote]
    curves: Mapping[str, DiscountCurve]
    curve_inputs: Mapping[str, tuple[CurveInstrument, ...]]
    issues: tuple[QualityIssue, ...]
    snapshot_id: str = field(default="")

    @property
    def rejected(self) -> tuple[QualityIssue, ...]:
        return tuple(i for i in self.issues if i.severity == "reject")


def _snapshot_id(as_of: datetime, quotes: Mapping[str, Quote], curves: Mapping[str, tuple]) -> str:
    payload = {
        "as_of": as_of.isoformat(),
        "quotes": [
            [q.bond_id, q.quote_type, repr(q.bid), repr(q.ask), q.timestamp.isoformat()]
            for _, q in sorted(quotes.items())
        ],
        "curves": {
            cid: [[i.kind, repr(i.tenor), repr(i.rate), i.frequency] for i in insts]
            for cid, insts in sorted(curves.items())
        },
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def build_snapshot(
    as_of: datetime,
    quotes: Iterable[Quote],
    curve_instruments: Mapping[str, Iterable[CurveInstrument]] | None = None,
    *,
    max_age: timedelta = timedelta(days=5),
    extra_issues: Iterable[QualityIssue] = (),
) -> MarketSnapshot:
    as_of = to_naive_utc(as_of)
    issues: list[QualityIssue] = list(extra_issues)

    # de-duplicate deterministically: latest timestamp wins (ties: by values)
    by_bond: dict[str, list[Quote]] = {}
    for q in quotes:
        by_bond.setdefault(q.bond_id, []).append(q)
    accepted: dict[str, Quote] = {}
    for bond_id in sorted(by_bond):
        candidates = sorted(by_bond[bond_id], key=lambda q: (q.timestamp, q.quote_type, q.bid, q.ask))
        if len(candidates) > 1:
            issues.append(
                QualityIssue(bond_id, "DUPLICATE", f"{len(candidates)} quotes; latest kept", "warn")
            )
        latest = candidates[-1]
        found = check_quote(latest, as_of, max_age)
        issues.extend(found)
        if not any(i.severity == "reject" for i in found):
            accepted[bond_id] = latest

    curves: dict[str, DiscountCurve] = {}
    inputs: dict[str, tuple[CurveInstrument, ...]] = {}
    for curve_id, insts in sorted((curve_instruments or {}).items()):
        insts_t = tuple(sorted(insts, key=lambda i: i.tenor))
        try:
            curves[curve_id] = bootstrap(curve_id, as_of.date(), list(insts_t))
            inputs[curve_id] = insts_t
        except BondEngineError as exc:
            issues.append(QualityIssue(curve_id, exc.code, exc.message, "reject"))

    return MarketSnapshot(
        as_of=as_of,
        quotes=MappingProxyType(accepted),
        curves=MappingProxyType(curves),
        curve_inputs=MappingProxyType(inputs),
        issues=tuple(issues),
        snapshot_id=_snapshot_id(as_of, accepted, inputs),
    )
