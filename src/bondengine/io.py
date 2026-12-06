"""File loaders/writers.  Every bad row becomes a typed rejection, never a crash.

bonds.csv   - one term sheet per row (see README for the column reference);
              .json files hold a list of the same objects.
quotes.csv  - bond_id, quote_type (clean_price|yield), bid, ask, timestamp (ISO 8601)
curves.csv  - curve_id, kind (par|zero), tenor_years, rate, frequency (par only)
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

from .curves import CurveInstrument
from .errors import BondEngineError
from .marketdata import QualityIssue, Quote, parse_quote
from .termsheet import BondSpec, termsheet_from_mapping

Rejection = tuple[str, str, str]  # (subject, code, message)


def _read_rows(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list) or not all(isinstance(x, dict) for x in data):
            raise ValueError(f"{path}: expected a JSON list of objects")
        return [dict(x) for x in data]
    try:
        with path.open(newline="", encoding="utf-8-sig") as fh:
            return list(csv.DictReader(fh))
    except csv.Error as exc:  # e.g. a 100 MB field: a file-level error, not a crash
        raise ValueError(f"{path}: unreadable CSV: {exc}") from None


def load_bonds(path: str | Path) -> tuple[list[BondSpec], list[Rejection]]:
    specs: list[BondSpec] = []
    rejected: list[Rejection] = []
    seen: set[str] = set()
    for i, row in enumerate(_read_rows(path), start=1):
        subject = str(row.get("bond_id") or f"row {i}").strip()
        try:
            spec = termsheet_from_mapping(row)
        except BondEngineError as exc:
            rejected.append((subject, exc.code, exc.message))
            continue
        if spec.bond_id in seen:
            rejected.append((subject, "DUPLICATE_BOND_ID", f"bond_id {spec.bond_id} appears more than once"))
            continue
        seen.add(spec.bond_id)
        specs.append(spec)
    return specs, rejected


def load_quotes(path: str | Path) -> tuple[list[Quote], list[QualityIssue]]:
    quotes: list[Quote] = []
    issues: list[QualityIssue] = []
    for i, row in enumerate(_read_rows(path), start=1):
        try:
            quotes.append(parse_quote(row))
        except BondEngineError as exc:
            issues.append(QualityIssue(str(row.get("bond_id") or f"row {i}"), exc.code, exc.message, "reject"))
    return quotes, issues


def load_curves(path: str | Path) -> tuple[dict[str, list[CurveInstrument]], list[QualityIssue]]:
    curves: dict[str, list[CurveInstrument]] = {}
    issues: list[QualityIssue] = []
    for i, row in enumerate(_read_rows(path), start=1):
        row = {str(k).strip().lower(): v for k, v in row.items() if k is not None}
        cid = str(row.get("curve_id") or "").strip()
        try:
            if not cid:
                raise ValueError("missing curve_id")
            freq_raw = str(row.get("frequency") or "2").strip()
            inst = CurveInstrument(
                kind=str(row["kind"]).strip().lower(),
                tenor=float(row["tenor_years"]),
                rate=float(row["rate"]),
                frequency=int(float(freq_raw)),
            )
        except BondEngineError as exc:
            issues.append(QualityIssue(cid or f"row {i}", exc.code, exc.message, "reject"))
            continue
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            issues.append(QualityIssue(cid or f"row {i}", "MALFORMED", f"row {i}: {exc}", "reject"))
            continue
        curves.setdefault(cid, []).append(inst)
    return curves, issues


def write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _fmt(v) for k, v in row.items()})


def _fmt(v: Any) -> Any:
    if isinstance(v, float):
        return "" if math.isnan(v) else repr(v)
    return v
