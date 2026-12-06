"""File-to-results pipeline shared by the CLI, the demo and the tests."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time
from pathlib import Path

from .engine import PricingEngine, PricingResult
from .invariants import InvariantCheck, check_result
from .io import load_bonds, load_curves, load_quotes
from .marketdata import MarketSnapshot, build_snapshot


@dataclass(frozen=True)
class PipelineRun:
    engine: PricingEngine
    snapshot: MarketSnapshot
    result: PricingResult
    invariants: list[InvariantCheck]


def run_files(
    bonds_path: str | Path,
    quotes_path: str | Path,
    trade_date: date,
    curves_path: str | Path | None = None,
    as_of: datetime | None = None,
) -> PipelineRun:
    specs, bond_rejections = load_bonds(bonds_path)
    quotes, quote_issues = load_quotes(quotes_path)
    curve_insts, curve_issues = load_curves(curves_path) if curves_path else ({}, [])
    snapshot = build_snapshot(
        as_of or datetime.combine(trade_date, time(18, 0)),
        quotes,
        curve_insts,
        extra_issues=[*quote_issues, *curve_issues],
    )
    engine = PricingEngine(specs, trade_date, extra_rejections=tuple(bond_rejections))
    result = engine.price(snapshot)
    return PipelineRun(engine, snapshot, result, check_result(engine, result))
