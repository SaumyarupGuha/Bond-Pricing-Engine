"""End-to-end demonstration run (what ``make run`` / ``docker run`` executes).

1. Price the sample evaluation data (bonds, quotes, curves) -> results CSV.
2. Prove the runtime invariants on that output.
3. Out-of-sample: a seeded synthetic universe across every convention; check
   the engine recovers the hidden spreads used to generate its quotes.
4. Incremental ticks: latency + proof that incremental == full reprice.
5. Benchmarks: throughput (4 implementations), scaling, latency, determinism.
6. Demand elasticity + uniform-price auction for a new issue; decimal settlement.
7. Write out/report.html, *.csv, *.json and print a console summary.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from dataclasses import asdict, replace
from datetime import date, datetime, timedelta
from datetime import time as dtime
from pathlib import Path

import numpy as np

from . import auction, demand, kernels as K, report as R
from .analytics import analytics_from_yield, clean_from_yield, dirty_from_yield, yield_from_clean
from .audit import environment, file_sha256
from .benchmark import run_benchmarks
from .compiler import CompileCache, compile_bond, settlement_date
from .conventions import DayCount
from .dates import add_months
from .engine import FLOAT_COLUMNS, PricingEngine
from .invariants import check_result
from .io import write_csv
from .marketdata import build_snapshot
from .pipeline import run_files
from .settlement import trade_settlement
from .synthetic import generate_curves, generate_quotes, generate_universe
from .termsheet import BondSpec

DEFAULT_TRADE_DATE = date(2026, 12, 4)


def _pct(x: float) -> str:
    return "-" if math.isnan(x) else f"{100 * x:.4f}%"


def _bp(x: float) -> str:
    return "-" if math.isnan(x) else f"{1e4 * x:.2f}"


def _log(msg: str) -> None:
    print(msg, flush=True)


def run_demo(
    data_dir: str | Path = "data/sample",
    out_dir: str | Path = "out",
    trade_date: date = DEFAULT_TRADE_DATE,
    synthetic_bonds: int = 5_000,
    bench_bonds: int = 250_000,
    seed: int = 20261204,
) -> dict:
    t_start = time.perf_counter()
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    K.warmup()
    timings["jit_warmup_s"] = time.perf_counter() - t0

    # ---------------------------------------------------------------- 1. sample
    _log("[1/6] pricing sample evaluation data ...")
    paths = {k: data_dir / f"{k}.csv" for k in ("bonds", "quotes", "curves")}
    t0 = time.perf_counter()
    run = run_files(paths["bonds"], paths["quotes"], trade_date, paths["curves"])
    timings["sample_pipeline_s"] = time.perf_counter() - t0
    res = run.result
    write_csv(out_dir / "pricing_results.csv", res.rows())

    # ---------------------------------------------------------------- 3. synthetic
    _log(f"[2/6] out-of-sample synthetic universe ({synthetic_bonds:,} bonds) ...")
    cache = CompileCache()
    t0 = time.perf_counter()
    specs = generate_universe(synthetic_bonds, seed, trade_date, cache=cache)
    timings["synthetic_generate_and_compile_s"] = time.perf_counter() - t0
    curve_insts = generate_curves(seed)
    truth: dict[str, tuple[str, float]] = {}
    quotes = generate_quotes(specs, trade_date, curve_insts, seed, cache=cache, truth=truth)
    as_of = datetime.combine(trade_date, dtime(18, 0))
    snap = build_snapshot(as_of, quotes, curve_insts)
    t0 = time.perf_counter()
    syn_engine = PricingEngine(specs, trade_date, cache=CompileCache())  # cold compile, timed
    timings["synthetic_cold_compile_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    syn = syn_engine.price(snap)
    timings["synthetic_full_price_s"] = time.perf_counter() - t0
    syn_checks = check_result(syn_engine, syn)
    write_csv(out_dir / "synthetic_results.csv", syn.rows())
    z_err, y_err = [], []
    for i, bid in enumerate(syn.bond_ids):
        kind, val = truth[bid]
        if syn.status[i] == "OK":
            got = syn["z_spread"][i] if kind == "z_spread" else syn["ytm"][i]
            (z_err if kind == "z_spread" else y_err).append(abs(got - val))
    recovery = {
        "z_spread_max_abs_error_bp": 1e4 * max(z_err) if z_err else math.nan,
        "ytm_max_abs_error_bp": 1e4 * max(y_err) if y_err else math.nan,
        "n_z": len(z_err),
        "n_y": len(y_err),
    }
    conv_mix = Counter(s.day_count.value for s in specs)

    # ---------------------------------------------------------------- 4. ticks
    _log("[3/6] incremental ticks ...")
    rng = np.random.default_rng(seed)
    base_quotes = list(quotes)
    tick_lat, tick_sizes = [], []
    cur = list(base_quotes)
    for k in range(40):
        j = int(rng.integers(len(cur)))
        q = cur[j]
        bump = 0.0001 if q.quote_type == "yield" else 0.01
        cur[j] = replace(q, bid=q.bid + bump, ask=q.ask + bump, timestamp=q.timestamp + timedelta(seconds=1 + k))
        s_k = build_snapshot(as_of, cur, curve_insts)
        t0 = time.perf_counter()
        syn_engine.update(s_k)
        tick_lat.append(time.perf_counter() - t0)
        tick_sizes.append(syn_engine.last_update_size)
    curve_bumped = {c: [replace(i, rate=i.rate + 0.0001) for i in v] for c, v in curve_insts.items()}
    s_curve = build_snapshot(as_of, cur, {**curve_insts, "SDL": curve_bumped["SDL"]})
    t0 = time.perf_counter()
    inc = syn_engine.update(s_curve)
    curve_tick_s = time.perf_counter() - t0
    curve_tick_size = syn_engine.last_update_size
    full = PricingEngine(specs, trade_date, cache=cache).price(s_curve)
    inc_diff = max(
        float(np.nanmax(np.abs(inc[c] - full[c]))) if np.isfinite(full[c]).any() else 0.0
        for c in FLOAT_COLUMNS
    )
    incremental = {
        "quote_tick_p50_ms": 1e3 * float(np.percentile(tick_lat, 50)),
        "quote_tick_p99_ms": 1e3 * float(np.percentile(tick_lat, 99)),
        "bonds_repriced_per_quote_tick": float(np.mean(tick_sizes)),
        "curve_tick_ms": 1e3 * curve_tick_s,
        "bonds_repriced_on_curve_tick": curve_tick_size,
        "max_abs_diff_incremental_vs_full": inc_diff,
        "status_identical": inc.status == full.status,
    }

    # ---------------------------------------------------------------- 5. bench
    _log(f"[4/6] benchmarks ({bench_bonds:,} bonds) ...")
    bench = run_benchmarks(syn_engine.store, target_bonds=bench_bonds, seed=seed)
    bench["compile_bonds_per_s"] = synthetic_bonds / timings["synthetic_cold_compile_s"]
    bench["engine_full_price_bonds_per_s"] = syn.n_input / timings["synthetic_full_price_s"]

    # ---------------------------------------------------------------- 6. demand
    _log("[5/6] demand elasticity and new-issue auction ...")
    demand_out = _demand_section(seed, trade_date)

    # ---------------------------------------------------------------- outputs
    _log("[6/6] writing report ...")
    env = environment()
    audit = {
        "environment": env,
        "inputs": {k: {"path": str(p), "sha256": file_sha256(p)} for k, p in paths.items()},
        "sample_snapshot_id": run.snapshot.snapshot_id,
        "synthetic_seed": seed,
        "trade_date": trade_date.isoformat(),
    }
    invariants = {
        "sample": [asdict(c) for c in run.invariants],
        "synthetic": [asdict(c) for c in syn_checks],
    }
    timings["total_s"] = time.perf_counter() - t_start
    summary = {
        "sample": {"input": res.n_input, "priced": res.n_ok, "rejected": res.n_rejected},
        "synthetic": {"input": syn.n_input, "priced": syn.n_ok, "rejected": syn.n_rejected},
        "invariant_violations": sum(c.violations for c in run.invariants + syn_checks),
        "recovery": recovery,
        "incremental": incremental,
        "timings": timings,
    }
    (out_dir / "benchmarks.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")
    (out_dir / "invariants.json").write_text(json.dumps(invariants, indent=2), encoding="utf-8")
    (out_dir / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps({**summary, "demand": demand_out}, indent=2, default=str),
                                          encoding="utf-8")
    html_doc = _render(run, syn, syn_checks, recovery, conv_mix, incremental, bench, demand_out, env, audit,
                       timings, trade_date)
    (out_dir / "report.html").write_text(html_doc, encoding="utf-8")
    _print_summary(run, summary, bench, out_dir)
    return summary


def _demand_section(seed: int, trade_date: date) -> dict:
    rng = np.random.default_rng(seed + 1)
    true_eps, log_a = 12.0, math.log(100.0) + 12.0 * math.log(100.0)
    p, q = demand.simulate_demand(rng, 500, true_eps, log_a, heteroskedastic=True)
    fit = demand.fit_constant_elasticity(p, q)
    cover = 0
    trials = 300
    for _ in range(trials):
        pp, qq = demand.simulate_demand(rng, 200, true_eps, log_a, heteroskedastic=True)
        f = demand.fit_constant_elasticity(pp, qq)
        cover += f.ci_low <= true_eps <= f.ci_high
    target_lots = 120.0
    p_star = demand.implied_clearing_price(fit, target_lots)

    issue = BondSpec("NEW-ISSUE-10Y", trade_date, add_months(trade_date, 120), 0.0710, 2, DayCount.THIRTY_360,
                     calendar="IN")
    cb = compile_bond(issue, settlement_date(issue, trade_date))
    y_star = yield_from_clean(cb, p_star)
    bids = [
        auction.Bid(f"INV{i:02d}", round(float(0.0710 + rng.normal(0, 0.0012)), 4), int(rng.integers(5, 60)))
        for i in range(40)
    ]
    target = 600
    res = auction.clear_uniform_price(bids, target)
    cut_clean = clean_from_yield(cb, res.cutoff_yield)
    a = analytics_from_yield(cb, res.cutoff_yield)
    st = trade_settlement("10000000", cut_clean, cb.accrued)
    return {
        "true_epsilon": true_eps,
        "fit": asdict(fit),
        "ci_coverage": cover / trials,
        "ci_trials": trials,
        "target_lots": target_lots,
        "implied_price": p_star,
        "implied_yield": y_star,
        "auction": {
            "bids": len(bids),
            "target": target,
            "total_bid": res.total_bid,
            "cutoff_yield": res.cutoff_yield,
            "total_allotted": res.total_allotted,
            "pro_rata_fraction": res.pro_rata_fraction,
            "winners": sum(1 for x in res.allotments if x > 0),
            "cutoff_clean_price": cut_clean,
            "cutoff_dirty_price": dirty_from_yield(cb, res.cutoff_yield),
            "modified_duration": a.modified_duration,
            "yield_elasticity": a.yield_elasticity,
        },
        "settlement_example": {k: str(v) for k, v in asdict(st).items()},
    }


def _render(run, syn, syn_checks, recovery, conv_mix, inc, bench, dem, env, audit, timings, trade_date) -> str:
    res = run.result
    v = res.values
    rows = []
    for i, bid in enumerate(res.bond_ids):
        rows.append([
            bid, res.status[i], res.settlement[i].isoformat(), v["clean"][i], v["dirty"][i], v["accrued"][i],
            _pct(v["ytm"][i]), _pct(v["ytw"][i]), res.ytw_date[i].isoformat() if res.ytw_date[i] else "-",
            v["modified_duration"][i], v["convexity"][i], v["dv01"][i], _bp(v["z_spread"][i]), _bp(v["g_spread"][i]),
        ])
    for bid, code, _ in res.compile_rejections:
        rows.append([bid, code] + ["-"] * 12)
    price_table = R.table(
        ["Bond", "Status", "Settle", "Clean", "Dirty", "Accrued", "YTM", "YTW", "YTW date", "Mod dur",
         "Convexity", "DV01", "Z (bp)", "G (bp)"], rows)
    issues = [[b, c, m] for b, c, m in res.compile_rejections]
    issues += [[i.subject, i.code, f"[{i.severity}] {i.message}"] for i in run.snapshot.issues]
    issues += [[res.bond_ids[i], res.status[i], res.messages[i]] for i in range(len(res.bond_ids))
               if res.status[i] != "OK"]
    issue_table = R.table(["Subject", "Code", "Detail"], issues)

    def inv_rows(checks):
        return [[c.name, c.description, c.checked, c.violations, R.status_cell(c.passed)] for c in checks]

    headers = ["Invariant", "Meaning", "Rows checked", "Violations", "Result"]
    inv_html = _unescape_status(R.table(headers, inv_rows(run.invariants)))
    inv_syn = _unescape_status(R.table(headers, inv_rows(syn_checks)))

    # price-yield chart for a sample bond: exact curve vs duration tangent (shows convexity)
    chart_bond = "SAMPLE-GSEC-2036"
    cb = next(b for b in run.engine.store.bonds if b.spec.bond_id == chart_bond)
    k = res.index_of(chart_bond)
    y0, p0, mod = v["ytm"][k], v["clean"][k], v["modified_duration"][k]
    ys = np.linspace(0.02, 0.13, 56)
    exact = [(float(y) * 100, clean_from_yield(cb, float(y))) for y in ys]
    dirty0 = v["dirty"][k]
    tangent = [(float(y) * 100, p0 - mod * dirty0 * (float(y) - y0)) for y in ys]
    py_chart = R.line_chart(
        f"{chart_bond}: price vs yield", [("Exact price", "--series-1", exact),
                                          ("Duration (linear) estimate", "--series-2", tangent)],
        "Yield (%)", "Clean price", xfmt=lambda x: f"{x:.0f}", yfmt=lambda x: f"{x:.0f}",
        marker=(y0 * 100, p0, f"market {y0 * 100:.2f}%"))
    thr = bench["price_throughput_bonds_per_s"]
    thr_chart = R.dot_plot_log("Price-from-yield throughput", [(k_.replace("_", " "), v_) for k_, v_ in thr.items()],
                               "bonds per second (log scale)")
    scal = [(int(k_), v_ / 1e6) for k_, v_ in bench["thread_scaling_bonds_per_s"].items()]
    scal_chart = R.line_chart("Thread scaling", [("Throughput", "--series-1", scal)], "Numba threads",
                              "Million bonds / s", xfmt=lambda x: f"{x:g}", yfmt=lambda x: f"{x:g}")
    lat = bench["latency"]
    lat_rows = [[name.replace("_", " "), d["p50_us"], d["p99_us"], d["p999_us"]] for name, d in lat.items()
                if isinstance(d, dict)]
    sv = bench["solver"]
    best_thr = max(thr.values())
    tiles = R.tiles([
        ("sample bonds priced", f"{res.n_ok} / {res.n_input}"),
        ("rejected with reason code", str(res.n_rejected)),
        ("invariant violations", str(sum(c.violations for c in run.invariants + syn_checks))),
        ("peak throughput (bonds/s)", f"{best_thr / 1e6:.1f} M"),
        ("p99 single-bond price", f"{lat['price_from_yield']['p99_us']:.1f} µs"),
        ("deterministic across threads", "yes" if bench["deterministic_across_thread_counts"] else "NO"),
    ])
    fit = dem["fit"]
    au = dem["auction"]
    body = [
        tiles,
        "<h2>Sample evaluation data - pricing results</h2>",
        R.card(price_table),
        "<h2>Rejections and data-quality issues (every one has a reason code)</h2>",
        R.card(issue_table),
        "<h2>Runtime invariants - sample run</h2>", R.card(inv_html),
        f"<h2>Out-of-sample universe ({syn.n_input:,} random bonds, every convention)</h2>",
        R.card(R.table(["Metric", "Value"], [
            ["bonds priced / input", f"{syn.n_ok:,} / {syn.n_input:,}"],
            ["day-count mix", ", ".join(f"{k_}: {v_}" for k_, v_ in sorted(conv_mix.items()))],
            ["max |Z-spread recovered - true| (bp)", f"{recovery['z_spread_max_abs_error_bp']:.2e}"],
            ["max |YTM recovered - true| (bp)", f"{recovery['ytm_max_abs_error_bp']:.2e}"],
        ]) + inv_syn),
        "<h2>Charts</h2><div class='charts'>",
        R.card(py_chart), R.card(thr_chart), R.card(scal_chart), "</div>",
        "<h2>Performance</h2>",
        R.card(R.table(["Single call (one bond)", "p50 µs", "p99 µs", "p99.9 µs"], lat_rows, 2)),
        R.card(R.table(["Metric", "Value"], [
            ["benchmark universe", f"{bench['universe']['tiled_bonds']:,} bonds / {bench['universe']['cashflows']:,} cash flows"],
            ["yield-solve throughput (bonds/s)", f"{bench['yield_solve_throughput_bonds_per_s']:,.0f}"],
            ["full-risk throughput (bonds/s)", f"{bench['risk_throughput_bonds_per_s']:,.0f}"],
            ["solver: converged / mean iters / max iters", f"{sv['converged_fraction']:.4f} / {sv['mean_iterations']:.2f} / {sv['max_iterations']}"],
            ["solver: max |yield round-trip error|", f"{sv['max_abs_yield_roundtrip_error']:.2e}"],
            ["kernel vs pure-Python reference: bitwise-equal share", f"{bench['reference_parity']['bitwise_equal_fraction']:.4f}"],
            ["kernel vs reference: max relative diff", f"{bench['reference_parity']['max_rel_diff']:.2e}"],
            ["compile (cold path) bonds/s", f"{bench['compile_bonds_per_s']:,.0f}"],
            ["engine full reprice bonds/s (incl. Python orchestration)", f"{bench['engine_full_price_bonds_per_s']:,.0f}"],
            ["quote tick p50 / p99 (ms)", f"{inc['quote_tick_p50_ms']:.2f} / {inc['quote_tick_p99_ms']:.2f}"],
            ["curve tick (ms) / bonds repriced", f"{inc['curve_tick_ms']:.1f} / {inc['bonds_repriced_on_curve_tick']:,}"],
            ["incremental vs full: max |diff| / statuses identical", f"{inc['max_abs_diff_incremental_vs_full']:.2e} / {inc['status_identical']}"],
        ])),
        "<h2>Price elasticity of demand and new-issue auction</h2>",
        R.card(R.table(["Metric", "Value"], [
            ["true elasticity (simulated)", f"{dem['true_epsilon']:.2f}"],
            ["estimated elasticity (HC1 95% CI)", f"{fit['epsilon']:.3f}  [{fit['ci_low']:.3f}, {fit['ci_high']:.3f}]"],
            [f"CI coverage over {dem['ci_trials']} simulations (target 95%)", f"{100 * dem['ci_coverage']:.1f}%"],
            [f"implied clearing price for {dem['target_lots']:.0f} lots", f"{dem['implied_price']:.4f} (yield {_pct(dem['implied_yield'])})"],
            ["auction: bids / target / total bid (lots)", f"{au['bids']} / {au['target']} / {au['total_bid']}"],
            ["auction: cut-off yield / allotted / pro-rata at cut-off", f"{_pct(au['cutoff_yield'])} / {au['total_allotted']} / {au['pro_rata_fraction']:.4f}"],
            ["cut-off clean price / mod. duration / yield elasticity", f"{au['cutoff_clean_price']:.4f} / {au['modified_duration']:.4f} / {au['yield_elasticity']:.4f}"],
            ["settlement of 1 crore face at cut-off (Decimal)", f"principal {dem['settlement_example']['principal']} + accrued {dem['settlement_example']['accrued_interest']} = {dem['settlement_example']['total']}"],
        ])),
        "<h2>Audit and environment</h2>",
        R.card(R.table(["Key", "Value"], [[k_, v_] for k_, v_ in env.items()]
                       + [["sample snapshot id", audit["sample_snapshot_id"]]]
                       + [[f"input {k_}", d["sha256"]] for k_, d in audit["inputs"].items()]
                       + [[f"timing {k_}", f"{v_:.2f} s"] for k_, v_ in timings.items()])),
    ]
    return R.page("Bond Pricing Engine - run report", f"Trade date {trade_date.isoformat()} · engine "
                  f"{env['engine_version']} · commit {env['git_sha'][:12]}", "".join(body))


def _unescape_status(s: str) -> str:
    for mark in ('<span class="ok">&#10003; pass</span>', '<span class="bad">&#10007; FAIL</span>'):
        s = s.replace(R.esc(mark), mark)
    return s


def _print_summary(run, summary, bench, out_dir: Path) -> None:
    res = run.result
    print("\n" + "=" * 78)
    print("BOND PRICING ENGINE - END-TO-END RUN")
    print("=" * 78)
    hdr = f"{'bond':32s} {'status':22s} {'clean':>10s} {'ytm %':>8s} {'mod dur':>8s} {'Z bp':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for row in res.rows():
        clean, ytm, md, z = row["clean"], row["ytm"], row["modified_duration"], row["z_spread"]
        print(f"{row['bond_id'][:32]:32s} {row['status'][:22]:22s} "
              f"{'-' if math.isnan(clean) else f'{clean:10.4f}':>10s} "
              f"{'-' if math.isnan(ytm) else f'{100 * ytm:8.4f}':>8s} "
              f"{'-' if math.isnan(md) else f'{md:8.4f}':>8s} "
              f"{'-' if math.isnan(z) else f'{1e4 * z:7.2f}':>7s}")
    s = summary
    thr = bench["price_throughput_bonds_per_s"]
    print("-" * len(hdr))
    print(f"sample   : {s['sample']['priced']}/{s['sample']['input']} priced, {s['sample']['rejected']} rejected "
          "(each with a reason code)")
    print(f"synthetic: {s['synthetic']['priced']:,}/{s['synthetic']['input']:,} priced; Z-spread recovery error "
          f"{s['recovery']['z_spread_max_abs_error_bp']:.1e} bp")
    print(f"invariant violations: {s['invariant_violations']}")
    print("throughput (bonds/s): " + ", ".join(f"{k}={v:,.0f}" for k, v in thr.items()))
    print(f"deterministic across thread counts: {bench['deterministic_across_thread_counts']}")
    print(f"incremental == full reprice: max |diff| {s['incremental']['max_abs_diff_incremental_vs_full']:.1e}")
    print(f"total wall time: {s['timings']['total_s']:.1f} s")
    print(f"outputs: {out_dir.resolve()} (report.html, pricing_results.csv, benchmarks.json, ...)")
    print("=" * 78)
