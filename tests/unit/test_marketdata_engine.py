"""Market-data quality gates, snapshots, engine (full / incremental / concurrent)."""

import math
import threading
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from bondengine.compiler import CompileCache
from bondengine.curves import CurveInstrument as CI
from bondengine.engine import FLOAT_COLUMNS, PricingEngine
from bondengine.errors import MarketDataError
from bondengine.marketdata import Quote, build_snapshot, check_quote, parse_quote
from tests.conftest import AS_OF, TRADE_DATE


def q(bond="B", qt="clean_price", bid=99.0, ask=99.5, ts=AS_OF - timedelta(hours=1)):
    return Quote(bond, qt, bid, ask, ts)


@pytest.mark.parametrize(
    "quote,code",
    [
        (q(bid=math.nan), "MALFORMED"),
        (q(bid=-1.0), "NON_POSITIVE_PRICE"),
        (q(bid=1500.0, ask=1501.0), "PRICE_OUT_OF_BOUNDS"),
        (q(bid=100.0, ask=99.0), "CROSSED"),
        (q(qt="yield", bid=0.06, ask=0.07), "CROSSED"),  # bid yield must be >= ask yield
        (q(qt="yield", bid=2.0, ask=1.9), "YIELD_OUT_OF_BOUNDS"),
        (q(ts=AS_OF - timedelta(days=10)), "STALE"),
        (q(ts=AS_OF + timedelta(hours=1)), "FUTURE_TIMESTAMP"),
    ],
)
def test_quality_gates_reject(quote, code):
    issues = check_quote(quote, AS_OF, timedelta(days=5))
    assert [i.code for i in issues if i.severity == "reject"] == [code]


def test_wide_spread_is_a_warning_not_a_rejection():
    issues = check_quote(q(bid=90.0, ask=100.0), AS_OF, timedelta(days=5))
    assert [(i.code, i.severity) for i in issues] == [("WIDE_SPREAD", "warn")]


def test_parse_quote():
    good = parse_quote({"bond_id": "X", "quote_type": "Yield", "bid": "0.07", "ask": "0.069",
                        "timestamp": "2026-12-04T10:00:00+05:30"})
    assert good.timestamp == datetime(2026, 12, 4, 4, 30)  # tz-aware -> naive UTC
    assert good.mid == pytest.approx(0.0695)
    for bad in ({"bond_id": "X"}, {"bond_id": "", "quote_type": "yield", "bid": 1, "ask": 1, "timestamp": "2026-01-01"},
                {"bond_id": "X", "quote_type": "spread", "bid": 1, "ask": 1, "timestamp": "2026-01-01"},
                {"bond_id": "X", "quote_type": "yield", "bid": "x", "ask": 1, "timestamp": "2026-01-01"}):
        with pytest.raises(MarketDataError):
            parse_quote(bad)


def test_snapshot_dedup_hash_and_curve_failures():
    older = q(bid=98.0, ask=98.5, ts=AS_OF - timedelta(hours=3))
    newer = q(bid=99.0, ask=99.5)
    s1 = build_snapshot(AS_OF, [older, newer], {"G": [CI("par", 1, 0.05)]})
    assert s1.quotes["B"] == newer and any(i.code == "DUPLICATE" for i in s1.issues)
    s2 = build_snapshot(AS_OF, [newer, older], {"G": [CI("par", 1, 0.05)]})
    assert s1.snapshot_id == s2.snapshot_id  # order-independent content hash
    s3 = build_snapshot(AS_OF, [replace(newer, ask=99.6)], {"G": [CI("par", 1, 0.05)]})
    assert s3.snapshot_id != s1.snapshot_id
    s4 = build_snapshot(AS_OF, [newer], {"BAD": [CI("par", 1, 0.05), CI("zero", 1, 0.05)]})
    assert "BAD" not in s4.curves and s4.rejected[0].code == "CURVE_ERROR"
    with pytest.raises(TypeError):
        s1.quotes["X"] = newer  # read-only mapping
    aware = build_snapshot(AS_OF.replace(tzinfo=timezone.utc), [newer])
    assert aware.as_of == AS_OF


# ---------------------------------------------------------------- engine
EXPECTED_STATUS = {
    "SAMPLE-EUR-STYLE-2035": "NO_QUOTE",
    "SAMPLE-ACT360-2027": "NO_QUOTE",
    "BAD-MATURITY-BEFORE-ISSUE": "INVALID_TERM_SHEET",
    "BAD-AMBIGUOUS-DAYCOUNT": "UNSUPPORTED_CONVENTION",
    "BAD-MATURED-2025": "INVALID_SETTLEMENT",
    "BAD-OFF-CYCLE-FIRST-COUPON": "INVALID_TERM_SHEET",
}


def test_sample_run_statuses(sample_run):
    res = sample_run.result
    rows = {(r["bond_id"], r["status"]) for r in res.rows()}
    for bond, status in EXPECTED_STATUS.items():
        assert (bond, status) in rows
    assert ("SAMPLE-GSEC-2031", "DUPLICATE_BOND_ID") in rows
    assert res.n_ok == 14 and res.n_input == 21 and res.n_rejected == 7
    assert all(c.passed for c in sample_run.invariants)


def test_sample_spreads_recover_generation_inputs(sample_run):
    """data/sample/quotes.csv was generated from the curves plus known Z-spreads."""
    res = sample_run.result
    expected_bp = {"SAMPLE-GSEC-2031": 6, "SAMPLE-GSEC-2036": 4, "SAMPLE-CORP-AAA-2029": 92,
                   "SAMPLE-NBFC-LONGSTUB-2028": 260, "SAMPLE-MONTHLY-EOM-2027": 310}
    for bond, bp in expected_bp.items():
        assert res["z_spread"][res.index_of(bond)] * 1e4 == pytest.approx(bp, abs=0.05)


def test_result_is_immutable(sample_run):
    with pytest.raises(ValueError):
        sample_run.result["clean"][0] = 1.0
    with pytest.raises(TypeError):
        sample_run.result.values["clean"] = None


def test_engine_recovers_hidden_truth_on_synthetic_universe(synthetic_market):
    m = synthetic_market
    eng = PricingEngine(m["specs"], TRADE_DATE, cache=m["cache"])
    res = eng.price(m["snapshot"])
    assert res.n_ok == len(m["specs"])
    for i, bid in enumerate(res.bond_ids):
        kind, val = m["truth"][bid]
        got = res["z_spread"][i] if kind == "z_spread" else res["ytm"][i]
        assert abs(got - val) < 2e-7, bid  # limited only by quotes rounded to 6 decimals


def _assert_same(a, b, exact: bool):
    assert a.status == b.status and a.ytw_date == b.ytw_date
    for c in FLOAT_COLUMNS:
        x, y = a[c], b[c]
        assert np.array_equal(np.isnan(x), np.isnan(y)), c
        if exact:
            assert np.array_equal(x[~np.isnan(x)], y[~np.isnan(y)]), c
        else:
            assert np.allclose(x, y, rtol=0, atol=1e-10, equal_nan=True), c


@pytest.mark.parametrize("warm_start", [False, True])
def test_incremental_update_equals_full_reprice(synthetic_market, warm_start):
    m = synthetic_market
    eng = PricingEngine(m["specs"], TRADE_DATE, cache=m["cache"], warm_start=warm_start)
    eng.price(m["snapshot"])
    quotes = list(m["quotes"])
    rng = np.random.default_rng(5)
    for k in range(15):
        j = int(rng.integers(len(quotes)))
        bump = 0.0002 if quotes[j].quote_type == "yield" else 0.05
        quotes[j] = replace(quotes[j], bid=quotes[j].bid + bump, ask=quotes[j].ask + bump)
    curves = dict(m["curves"])
    curves["SDL"] = [replace(i, rate=i.rate + 0.0003) for i in curves["SDL"]]
    del quotes[0]  # a bond losing its quote must become NO_QUOTE incrementally
    snap = build_snapshot(AS_OF, quotes, curves)
    inc = eng.update(snap)
    full = PricingEngine(m["specs"], TRADE_DATE, cache=m["cache"]).price(snap)
    _assert_same(inc, full, exact=not warm_start)
    assert inc.snapshot_id == snap.snapshot_id
    assert inc.status[inc.index_of(m["quotes"][0].bond_id)] == "NO_QUOTE"
    sdl = sum(1 for s in m["specs"] if s.curve_id == "SDL")
    assert sdl <= eng.last_update_size < len(m["specs"])  # only affected bonds were repriced


def test_unchanged_snapshot_reprices_nothing(synthetic_market):
    m = synthetic_market
    eng = PricingEngine(m["specs"], TRADE_DATE, cache=m["cache"])
    first = eng.update(m["snapshot"])  # first update falls back to a full price
    assert eng.last_update_size == len(m["specs"])
    again = eng.update(m["snapshot"])
    assert eng.last_update_size == 0
    _assert_same(first, again, exact=True)


def test_readers_never_see_a_torn_result(synthetic_market):
    """Single writer publishes immutable results; concurrent readers must always
    see an internally consistent result (dirty == clean + accrued, one snapshot)."""
    m = synthetic_market
    eng = PricingEngine(m["specs"], TRADE_DATE, cache=m["cache"])
    eng.price(m["snapshot"])
    snaps = []
    quotes = list(m["quotes"])
    for k in range(12):
        quotes = [replace(x, bid=x.bid * (1 + 1e-5), ask=x.ask * (1 + 1e-5)) for x in quotes]
        snaps.append(build_snapshot(AS_OF, quotes, m["curves"]))
    valid_ids = {m["snapshot"].snapshot_id} | {s.snapshot_id for s in snaps}
    errors: list[str] = []
    stop = threading.Event()

    def reader():
        while not stop.is_set():
            time.sleep(0.0005)  # yield the GIL so the writer is not starved
            r = eng.result
            ok = np.array([s == "OK" for s in r.status])
            if r.snapshot_id not in valid_ids:
                errors.append("unknown snapshot")
            if not np.allclose(r["dirty"][ok], r["clean"][ok] + r["accrued"][ok], atol=1e-9):
                errors.append("torn row")

    threads = [threading.Thread(target=reader) for _ in range(4)]
    for t in threads:
        t.start()
    for s in snaps:
        eng.update(s)
    stop.set()
    for t in threads:
        t.join()
    assert not errors and eng.result.snapshot_id == snaps[-1].snapshot_id


def test_bad_yield_quotes_become_numeric_errors_not_crashes():
    from bondengine.conventions import DayCount
    from bondengine.termsheet import BondSpec
    from datetime import date

    s = BondSpec("X", date(2024, 1, 15), date(2030, 1, 15), 0.07, 2, DayCount.ACT_ACT_ICMA, calendar="NULL")
    eng = PricingEngine([s], TRADE_DATE, cache=CompileCache())
    snap = build_snapshot(AS_OF, [Quote("X", "clean_price", 0.0001, 0.0002, AS_OF)])
    res = eng.price(snap)
    assert res.status[0] in ("OK", "PRICE_OUT_OF_RANGE")  # tiny price -> huge yield, or unattainable
    snap2 = build_snapshot(AS_OF, [Quote("X", "clean_price", 990.0, 991.0, AS_OF)])
    assert eng.price(snap2).status[0] == "OK"  # deep negative yield is still a valid number
