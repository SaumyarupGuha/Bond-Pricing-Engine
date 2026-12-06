"""Command-line interface.

  bondengine demo      end-to-end run on the sample data (+ benchmarks, report)
  bondengine price     price your own bonds/quotes/curves files -> CSV
  bondengine cashflows show one bond's schedule, cash flows and analytics
  bondengine generate  write a seeded synthetic out-of-sample data set
  bondengine bench     benchmarks only
  bondengine serve     REST API (FastAPI) on http://host:port/docs
  bondengine warmup    JIT-compile and cache the numeric kernels
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path

from .dates import parse_date
from .errors import BondEngineError


def _date(text: str) -> date:
    try:
        return parse_date(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _positive_int(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bondengine", description="Deterministic high-throughput bond pricing engine")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("demo", help="end-to-end run on sample data")
    d.add_argument("--data", default="data/sample")
    d.add_argument("--out", default="out")
    d.add_argument("--trade-date", type=_date, default=date(2026, 12, 4))
    d.add_argument("--synthetic-bonds", type=_positive_int, default=5_000)
    d.add_argument("--bench-bonds", type=_positive_int, default=250_000)
    d.add_argument("--seed", type=int, default=20261204)

    pr = sub.add_parser("price", help="price files")
    pr.add_argument("--bonds", required=True)
    pr.add_argument("--quotes", required=True)
    pr.add_argument("--curves")
    pr.add_argument("--trade-date", type=_date, required=True)
    pr.add_argument("--out", default="out/pricing_results.csv")

    c = sub.add_parser("cashflows", help="one bond's schedule and analytics")
    c.add_argument("--bonds", required=True)
    c.add_argument("--bond-id", required=True)
    c.add_argument("--trade-date", type=_date, required=True)
    grp = c.add_mutually_exclusive_group(required=True)
    grp.add_argument("--clean", type=float)
    grp.add_argument("--yield", dest="yld", type=float, help="decimal, e.g. 0.0712")

    g = sub.add_parser("generate", help="synthetic out-of-sample data set")
    g.add_argument("--n", type=_positive_int, default=1000)
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--trade-date", type=_date, default=date(2026, 12, 4))
    g.add_argument("--out", default="out/synthetic")

    b = sub.add_parser("bench", help="benchmarks only")
    b.add_argument("--synthetic-bonds", type=_positive_int, default=5_000)
    b.add_argument("--bench-bonds", type=_positive_int, default=250_000)
    b.add_argument("--seed", type=int, default=1)
    b.add_argument("--out", default="out/benchmarks.json")

    s = sub.add_parser("serve", help="REST API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)

    sub.add_parser("warmup", help="compile and cache kernels")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _dispatch(args)
    except BondEngineError as exc:
        print(f"error [{exc.code}]: {exc.message}", file=sys.stderr)
        return 2
    except (OSError, ValueError) as exc:  # missing/unreadable/undecodable input files
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _dispatch(args: argparse.Namespace) -> int:
    if args.command == "warmup":
        from .kernels import warmup

        warmup()
        print("kernels compiled and cached")
        return 0

    if args.command == "demo":
        from .demo import run_demo

        summary = run_demo(args.data, args.out, args.trade_date, args.synthetic_bonds, args.bench_bonds, args.seed)
        return 0 if summary["invariant_violations"] == 0 else 1

    if args.command == "price":
        from .io import write_csv
        from .pipeline import run_files

        run = run_files(args.bonds, args.quotes, args.trade_date, args.curves)
        write_csv(args.out, run.result.rows())
        bad = sum(c.violations for c in run.invariants)
        print(f"priced {run.result.n_ok}/{run.result.n_input} bonds "
              f"({run.result.n_rejected} rejected with reason codes); invariant violations: {bad}; -> {args.out}")
        for issue in run.snapshot.issues:
            print(f"  quote issue: {issue.subject} {issue.code} ({issue.severity})")
        return 0 if bad == 0 else 1

    if args.command == "cashflows":
        return _cashflows(args)

    if args.command == "generate":
        return _generate(args)

    if args.command == "bench":
        from .benchmark import run_benchmarks
        from .compiler import CompileCache, compile_universe
        from .synthetic import generate_universe

        cache = CompileCache()
        specs = generate_universe(args.synthetic_bonds, args.seed, date(2026, 12, 4), cache=cache)
        store = compile_universe(specs, date(2026, 12, 4), cache).store
        out = run_benchmarks(store, target_bonds=args.bench_bonds, seed=args.seed)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=2))
        return 0

    if args.command == "serve":
        import uvicorn

        from .api import create_app

        uvicorn.run(create_app(), host=args.host, port=args.port)
        return 0
    raise AssertionError(args.command)  # pragma: no cover


def _cashflows(args: argparse.Namespace) -> int:
    from .analytics import analytics_from_clean, analytics_from_yield
    from .compiler import compile_bond, settlement_date
    from .io import load_bonds

    specs, rejected = load_bonds(args.bonds)
    spec = next((s for s in specs if s.bond_id == args.bond_id), None)
    if spec is None:
        reason = next((f"{c}: {m}" for b, c, m in rejected if b == args.bond_id), "not found")
        print(f"bond {args.bond_id}: {reason}", file=sys.stderr)
        return 2
    cb = compile_bond(spec, settlement_date(spec, args.trade_date))
    a = analytics_from_clean(cb, args.clean) if args.clean is not None else analytics_from_yield(cb, args.yld)
    print(f"{spec.bond_id}  settlement {cb.settlement}  accrued {cb.accrued:.6f}  ex-coupon {cb.ex_coupon}")
    print(f"{'acc start':>10s} {'acc end':>10s} {'pay date':>10s} {'reg':>4s} {'t (periods)':>12s} "
          f"{'coupon':>10s} {'principal':>10s} {'cf/100 out':>11s}")
    for flow, t, cf in zip(cb.flows, cb.t, cb.cf):
        p = flow.period
        print(f"{p.acc_start!s:>10s} {p.acc_end!s:>10s} {p.pay_date!s:>10s} {'Y' if p.regular else 'N':>4s} "
              f"{t:12.6f} {flow.coupon:10.6f} {flow.principal:10.4f} {cf:11.6f}")
    for k, v in a.to_dict().items():
        print(f"  {k:20s} {v}")
    return 0


def _generate(args: argparse.Namespace) -> int:
    from .compiler import CompileCache
    from .synthetic import generate_curves, generate_quotes, generate_universe

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = CompileCache()
    specs = generate_universe(args.n, args.seed, args.trade_date, cache=cache)
    curves = generate_curves(args.seed)
    quotes = generate_quotes(specs, args.trade_date, curves, args.seed, cache=cache)
    rows = []
    for s in specs:
        m = s.to_mapping()
        for key in ("amortization", "call_schedule"):
            m[key] = ";".join(f"{d}:{v}" for d, v in m[key])
        rows.append({k: ("" if v is None else v) for k, v in m.items()})
    _write(out / "bonds.csv", rows)
    _write(out / "quotes.csv", [
        {"bond_id": q.bond_id, "quote_type": q.quote_type, "bid": repr(q.bid), "ask": repr(q.ask),
         "timestamp": q.timestamp.isoformat()} for q in quotes])
    _write(out / "curves.csv", [
        {"curve_id": cid, "kind": i.kind, "tenor_years": i.tenor, "rate": i.rate, "frequency": i.frequency}
        for cid, insts in curves.items() for i in insts])
    print(f"wrote {len(specs)} bonds, {len(quotes)} quotes, {sum(map(len, curves.values()))} curve points to {out}")
    return 0


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
