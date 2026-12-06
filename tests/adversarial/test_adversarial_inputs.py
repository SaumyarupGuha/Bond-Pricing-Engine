"""Hostile and malformed inputs.

Contract under attack: the engine NEVER crashes on bad data and NEVER drops a
row silently.  Every input bond comes out exactly once, either priced ("OK")
or with a machine-readable reason code; every published number is finite.
"""

import csv
import io
import json
import math
from datetime import timedelta

import numpy as np
import pytest
from fastapi.testclient import TestClient
from hypothesis import given, settings, strategies as st

from bondengine.api import create_app
from bondengine.cli import main
from bondengine.compiler import CompileCache
from bondengine.engine import FLOAT_COLUMNS, PricingEngine
from bondengine.io import load_bonds, load_curves, load_quotes
from bondengine.marketdata import Quote, build_snapshot
from bondengine.pipeline import run_files
from bondengine.synthetic import generate_curves, generate_quotes, generate_universe
from tests.conftest import AS_OF, SAMPLE, TRADE_DATE

KNOWN_STATUSES = {
    "OK", "NO_QUOTE", "NUMERIC_ERROR", "PRICE_OUT_OF_RANGE", "SOLVER_MAX_ITER", "BAD_SOLVER_INPUT",
    "INVALID_TERM_SHEET", "UNSUPPORTED_CONVENTION", "INVALID_SETTLEMENT", "DUPLICATE_BOND_ID",
}

with (SAMPLE / "bonds.csv").open(newline="", encoding="utf-8") as _fh:
    BOND_ROWS = list(csv.DictReader(_fh))
with (SAMPLE / "quotes.csv").open(newline="", encoding="utf-8") as _fh:
    QUOTE_ROWS = list(csv.DictReader(_fh))
BOND_FIELDS = list(BOND_ROWS[0])
QUOTE_FIELDS = list(QUOTE_ROWS[0])

GARBAGE = st.sampled_from([
    "", " ", "nan", "NaN", "inf", "-inf", "1e308", "-1", "0", "-0.0", "1e-320", "999999999999", "abc", "None",
    "null", "2026-02-30", "0001-01-01", "9999-12-31", "2026-13-01", "20261204", "1;2", ":", "2030-01-01:abc",
    "2030-01-01:0.5;2031-01-01:0.6", "ACT/ACT", "ACT/365", "30/360", "MODIFIED_FOLLOWING", "XX", "true",
    "\x00", "日本", "' OR 1=1 --", "=cmd|' /C calc'!A0", "a" * 5000, "0.07", "2", "12", "7",
]) | st.text(max_size=20)


def assert_contract(result, n_rows: int) -> None:
    rows = result.rows()
    assert len(rows) == n_rows  # conservation: nothing dropped, nothing invented
    assert result.n_ok + result.n_rejected == result.n_input == n_rows
    for r in rows:
        assert r["status"] in KNOWN_STATUSES, r
        if r["status"] == "OK":
            assert all(math.isfinite(r[c]) for c in ("clean", "dirty", "ytm", "modified_duration", "dv01")), r
        else:
            assert r["message"], r  # every rejection explains itself
    ok = np.array([s == "OK" for s in result.status], dtype=bool)
    for c in FLOAT_COLUMNS:
        v = result[c][ok]
        assert not np.isinf(v).any(), c


def write_rows(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


@st.composite
def corrupted_rows(draw, rows, fields):
    out = []
    for r in draw(st.lists(st.sampled_from(rows), min_size=1, max_size=12)):
        r = dict(r)
        for f in draw(st.lists(st.sampled_from(fields), max_size=4)):
            r[f] = draw(GARBAGE)
        out.append(r)
    return out


@settings(max_examples=60)
@given(st.data())
def test_fuzzed_files_never_crash_and_conserve_rows(tmp_path_factory, data):
    d = tmp_path_factory.mktemp("fuzz")
    bonds = data.draw(corrupted_rows(BOND_ROWS, BOND_FIELDS))
    quotes = data.draw(corrupted_rows(QUOTE_ROWS, QUOTE_FIELDS))
    write_rows(d / "bonds.csv", BOND_FIELDS, bonds)
    write_rows(d / "quotes.csv", QUOTE_FIELDS, quotes)
    run = run_files(d / "bonds.csv", d / "quotes.csv", TRADE_DATE, SAMPLE / "curves.csv")
    assert_contract(run.result, len(bonds))
    assert all(c.passed for c in run.invariants), [c for c in run.invariants if not c.passed]


@settings(max_examples=60)
@given(st.dictionaries(st.sampled_from(BOND_FIELDS + ["junk"]),
                       GARBAGE | st.integers() | st.floats() | st.booleans() | st.none()
                       | st.lists(st.integers(), max_size=3), max_size=20))
def test_arbitrary_json_term_sheets_are_rejected_with_codes(tmp_path_factory, obj):
    path = tmp_path_factory.mktemp("json") / "bonds.json"
    path.write_text(json.dumps([obj]), encoding="utf-8")
    specs, rejected = load_bonds(path)
    assert len(specs) + len(rejected) == 1
    if rejected:
        assert rejected[0][1] in KNOWN_STATUSES


def test_empty_and_header_only_files(tmp_path):
    empty = tmp_path / "empty.csv"
    empty.write_text("")
    header = tmp_path / "header.csv"
    header.write_text(",".join(BOND_FIELDS) + "\n")
    for path in (empty, header):
        assert load_bonds(path) == ([], [])
        assert load_quotes(path) == ([], [])
        assert load_curves(path) == ({}, [])
    run = run_files(header, header, TRADE_DATE)
    assert run.result.n_input == 0 and run.result.rows() == []


def test_unreadable_files_are_clean_cli_errors(tmp_path, capsys):
    binary = tmp_path / "bin.csv"
    binary.write_bytes(b"\xff\xfe\xfa\x00\x81garbage")
    huge = tmp_path / "huge.csv"
    huge.write_text("bond_id\n\"" + "x" * 200_000 + "\"\n")
    notalist = tmp_path / "x.json"
    notalist.write_text(json.dumps([1, 2, 3]))
    broken = tmp_path / "broken.json"
    broken.write_text("{not json")
    for bad in (binary, huge, notalist, broken, tmp_path):  # tmp_path: a directory
        code = main(["price", "--bonds", str(bad), "--quotes", str(SAMPLE / "quotes.csv"),
                     "--trade-date", "2026-12-04", "--out", str(tmp_path / "o.csv")])
        assert code == 2, bad
    assert "error" in capsys.readouterr().err


def test_bom_extra_columns_and_case_insensitive_headers(tmp_path):
    path = tmp_path / "bonds.csv"
    path.write_text("﻿BOND_ID,Issue_Date,MATURITY_DATE,coupon_rate,frequency,DAY_COUNT,unexpected\n"
                    "X1,2024-01-15,2030-01-15,0.07,2,30/360,whatever\n"
                    "X2,2024-01-15,2030-01-15,0.07,2,30/360,a,b,c\n", encoding="utf-8")
    specs, rejected = load_bonds(path)
    assert [s.bond_id for s in specs] == ["X1", "X2"] and not rejected


def test_hostile_quotes_are_gated():
    from bondengine.termsheet import BondSpec
    from bondengine.conventions import DayCount
    from datetime import date

    specs = [BondSpec(f"H{i}", date(2024, 1, 15), date(2030, 1, 15), 0.07, 2, DayCount.THIRTY_360) for i in range(8)]
    ts = AS_OF - timedelta(hours=1)
    quotes = [
        Quote("H0", "clean_price", math.nan, 100.0, ts),
        Quote("H1", "clean_price", math.inf, math.inf, ts),
        Quote("H2", "clean_price", -5.0, -4.0, ts),
        Quote("H3", "yield", 50.0, 49.0, ts),
        Quote("H4", "clean_price", 1e-9, 2e-9, ts),  # attainable only at an absurd yield
        Quote("H5", "clean_price", 101.0, 100.0, ts),  # crossed
        Quote("H6", "yield", -0.019, -0.02, ts),  # negative yields are real (EUR 2020): priced
        Quote("H7", "clean_price", 99.0, 99.5, ts + timedelta(days=3)),  # from the future
    ]
    eng = PricingEngine(specs, TRADE_DATE, cache=CompileCache())
    res = eng.price(build_snapshot(AS_OF, quotes))
    assert_contract(res, 8)
    st_ = dict(zip(res.bond_ids, res.status))
    for b in ("H0", "H1", "H2", "H3", "H5", "H7"):
        assert st_[b] == "NO_QUOTE"
    assert st_["H4"] in ("OK", "PRICE_OUT_OF_RANGE", "NUMERIC_ERROR")
    assert st_["H6"] == "OK" and res["ytm"][res.index_of("H6")] < 0


def test_quotes_for_unknown_bonds_and_duplicates_do_not_leak():
    run = run_files(SAMPLE / "bonds.csv", SAMPLE / "quotes.csv", TRADE_DATE, SAMPLE / "curves.csv")
    assert "UNKNOWN-BOND-XYZ" not in run.result.bond_ids
    assert run.result.bond_ids.count("SAMPLE-GSEC-2036") == 1


def test_large_universe_end_to_end():
    cache = CompileCache()
    specs = generate_universe(3000, 7, TRADE_DATE, cache=cache)
    curves = generate_curves(7)
    quotes = generate_quotes(specs, TRADE_DATE, curves, 7, cache=cache)
    res = PricingEngine(specs, TRADE_DATE, cache=cache).price(build_snapshot(AS_OF, quotes, curves))
    assert_contract(res, 3000)
    assert res.n_ok == 3000


# ---------------------------------------------------------------- API
@pytest.fixture(scope="module")
def client():
    return TestClient(create_app(), raise_server_exceptions=False)


@settings(max_examples=60)
@given(st.dictionaries(st.sampled_from(["issue_date", "maturity_date", "coupon_rate", "frequency", "day_count",
                                        "calendar", "call_schedule", "amortization", "ex_coupon_days"]),
                       GARBAGE | st.integers(-10**6, 10**6) | st.floats(allow_nan=False, allow_infinity=False),
                       max_size=4),
       st.one_of(st.none(), st.floats(-1e6, 1e6)))
def test_api_never_returns_500(client, overrides, price):
    term = {"bond_id": "F", "issue_date": "2024-03-15", "maturity_date": "2034-03-15", "coupon_rate": 0.075,
            "frequency": 2, "day_count": "30/360", **overrides}
    body = {"term_sheet": term, "trade_date": "2026-12-04"}
    body["clean_price" if price is not None else "yield"] = price if price is not None else 0.07
    r = client.post("/v1/analytics", json=body)
    assert r.status_code in (200, 422), r.text
    if r.status_code == 200:
        a = r.json()["analytics"]
        assert all(math.isfinite(a[k]) for k in ("clean", "dirty", "ytm"))


def test_api_rejects_malformed_json(client):
    r = client.post("/v1/analytics", content=b"{not json", headers={"content-type": "application/json"})
    assert r.status_code == 422
    r = client.post("/v1/auction", json={"target": 10, "bids": [{"bidder": "A", "yield": "x", "amount": 5}]})
    assert r.status_code == 422
    r = client.post("/v1/auction", json={"target": 10, "bids": [{"bidder": "A", "yield": 0.07, "amount": -5}]})
    assert r.status_code == 422


def test_csv_injection_survives_round_trip(tmp_path):
    """Hostile ids are data, never executed or mangled - and never crash the writer."""
    path = tmp_path / "bonds.csv"
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["bond_id", "issue_date", "maturity_date", "coupon_rate", "frequency", "day_count"])
    w.writerow(["=HYPERLINK(\"x\")", "2024-01-15", "2030-01-15", "0.07", "2", "30/360"])
    path.write_text(buf.getvalue())
    out = tmp_path / "res.csv"
    assert main(["price", "--bonds", str(path), "--quotes", str(SAMPLE / "quotes.csv"),
                 "--trade-date", "2026-12-04", "--out", str(out)]) == 0
    assert "HYPERLINK" in out.read_text()
