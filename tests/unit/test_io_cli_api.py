"""File loaders, CLI commands, REST API and the end-to-end demo/report."""

import csv
import json
import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from bondengine.api import create_app
from bondengine.cli import main
from bondengine.io import load_bonds, load_curves, load_quotes, write_csv
from tests.conftest import SAMPLE


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_loaders_reject_bad_rows_with_codes(tmp_path):
    specs, rej = load_bonds(SAMPLE / "bonds.csv")
    assert len(specs) == 18 and {c for _, c, _ in rej} == {"INVALID_TERM_SHEET", "UNSUPPORTED_CONVENTION",
                                                          "DUPLICATE_BOND_ID"}
    quotes, issues = load_quotes(SAMPLE / "quotes.csv")
    assert len(quotes) == 18 and [i.code for i in issues] == ["MALFORMED"]
    curves, cissues = load_curves(SAMPLE / "curves.csv")
    assert set(curves) == {"GSEC", "SDL"} and not cissues
    bad = tmp_path / "curves.csv"
    bad.write_text("curve_id,kind,tenor_years,rate,frequency\n,par,1,0.05,2\nG,swap,1,0.05,2\nG,par,x,0.05,2\n"
                   "G,par,2,0.05,\n")
    curves, cissues = load_curves(bad)
    assert [i.code for i in cissues] == ["MALFORMED", "CURVE_ERROR", "MALFORMED"] and len(curves["G"]) == 1
    js = tmp_path / "bonds.json"
    js.write_text(json.dumps([{"bond_id": "J", "issue_date": "2024-01-15", "maturity_date": "2030-01-15",
                               "coupon_rate": 0.07, "frequency": 2, "day_count": "30/360"}]))
    assert load_bonds(js)[0][0].bond_id == "J"
    js.write_text(json.dumps({"not": "a list"}))
    with pytest.raises(ValueError):
        load_bonds(js)


def test_write_csv_blanks_nan(tmp_path):
    path = tmp_path / "o" / "x.csv"
    write_csv(path, [{"a": math.nan, "b": 1.5, "c": "s"}])
    assert path.read_text().splitlines() == ["a,b,c", ",1.5,s"]
    write_csv(tmp_path / "empty.csv", [])
    assert (tmp_path / "empty.csv").read_text() == ""


def test_cli_price_cashflows_generate_roundtrip(tmp_path, capsys):
    out = tmp_path / "res.csv"
    code = main(["price", "--bonds", str(SAMPLE / "bonds.csv"), "--quotes", str(SAMPLE / "quotes.csv"),
                 "--curves", str(SAMPLE / "curves.csv"), "--trade-date", "2026-12-04", "--out", str(out)])
    assert code == 0
    rows = read_rows(out)
    assert len(rows) == 21 and sum(r["status"] == "OK" for r in rows) == 14
    assert main(["cashflows", "--bonds", str(SAMPLE / "bonds.csv"), "--bond-id", "SAMPLE-CORP-CALLABLE-2033",
                 "--trade-date", "2026-12-04", "--clean", "102.96"]) == 0
    text = capsys.readouterr().out
    assert "2033-07-10" in text and "ytw_date" in text
    assert main(["cashflows", "--bonds", str(SAMPLE / "bonds.csv"), "--bond-id", "BAD-AMBIGUOUS-DAYCOUNT",
                 "--trade-date", "2026-12-04", "--yield", "0.07"]) == 2
    # generated out-of-sample files feed straight back into the pricer
    gen = tmp_path / "syn"
    assert main(["generate", "--n", "60", "--seed", "3", "--out", str(gen)]) == 0
    res = tmp_path / "syn_res.csv"
    assert main(["price", "--bonds", str(gen / "bonds.csv"), "--quotes", str(gen / "quotes.csv"),
                 "--curves", str(gen / "curves.csv"), "--trade-date", "2026-12-04", "--out", str(res)]) == 0
    assert all(r["status"] == "OK" for r in read_rows(res))


def test_cli_errors(tmp_path, capsys):
    assert main(["price", "--bonds", str(tmp_path / "missing.csv"), "--quotes", "x", "--trade-date",
                 "2026-12-04"]) == 2
    with pytest.raises(SystemExit):
        main(["price", "--bonds", "a", "--quotes", "b", "--trade-date", "not-a-date"])
    with pytest.raises(SystemExit):
        main(["demo", "--synthetic-bonds", "0"])


def test_cli_bench_and_warmup(tmp_path):
    out = tmp_path / "b.json"
    assert main(["bench", "--synthetic-bonds", "50", "--bench-bonds", "2000", "--out", str(out)]) == 0
    data = json.loads(out.read_text())
    assert data["deterministic_across_thread_counts"] and data["solver"]["converged_fraction"] == 1.0
    assert main(["warmup"]) == 0


# ---------------------------------------------------------------- REST API
@pytest.fixture(scope="module")
def client():
    return TestClient(create_app())


TERM = {"bond_id": "API-1", "issue_date": "2024-03-15", "maturity_date": "2034-03-15", "coupon_rate": 0.075,
        "frequency": 2, "day_count": "30/360", "calendar": "IN",
        "call_schedule": "2029-03-15:101"}


def test_api_health_and_conventions(client):
    assert client.get("/health").json()["status"] == "ok"
    conv = client.get("/v1/conventions").json()
    assert "ACT/ACT-ICMA" in conv["day_counts"] and "IN" in conv["calendars"]


def test_api_analytics_with_curve(client):
    body = {"term_sheet": TERM, "trade_date": "2026-12-04", "clean_price": 101.25,
            "curve": [{"tenor": 1, "rate": 0.057}, {"tenor": 5, "rate": 0.064}, {"tenor": 10, "rate": 0.067}]}
    r = client.post("/v1/analytics", json=body)
    assert r.status_code == 200, r.text
    data = r.json()
    a = data["analytics"]
    assert abs(a["clean"] - 101.25) < 1e-9 and a["settlement"] == "2026-12-07"
    assert data["curve"]["z_spread"] > 0 and len(data["curve"]["key_rate_durations"]) == 3
    assert data["cashflows"][-1]["payment_date"] == "2034-03-15"
    by_yield = client.post("/v1/analytics", json={"term_sheet": TERM, "trade_date": "2026-12-04",
                                                  "yield": a["ytm"], "include_cashflows": False}).json()
    assert abs(by_yield["analytics"]["clean"] - 101.25) < 1e-9 and "cashflows" not in by_yield


@pytest.mark.parametrize(
    "body,status,code",
    [
        ({"term_sheet": {**TERM, "day_count": "ACT/ACT"}, "trade_date": "2026-12-04", "yield": 0.07}, 422,
         "UNSUPPORTED_CONVENTION"),
        ({"term_sheet": {**TERM, "maturity_date": "2020-01-01"}, "trade_date": "2026-12-04", "yield": 0.07}, 422,
         "INVALID_TERM_SHEET"),
        ({"term_sheet": TERM, "trade_date": "2040-01-01", "yield": 0.07}, 422, "INVALID_SETTLEMENT"),
        ({"term_sheet": TERM, "trade_date": "2026-12-04", "clean_price": -200.0}, 422, "BAD_SOLVER_INPUT"),
        ({"term_sheet": TERM, "trade_date": "2026-12-04"}, 422, None),  # neither price nor yield
        ({"term_sheet": TERM, "trade_date": "2026-12-04", "yield": 0.07, "clean_price": 100}, 422, None),
    ],
)
def test_api_errors_are_typed(client, body, status, code):
    r = client.post("/v1/analytics", json=body)
    assert r.status_code == status
    if code:
        assert r.json()["code"] == code


def test_api_auction(client):
    r = client.post("/v1/auction", json={"target": 300, "bids": [
        {"bidder": "A", "yield": 0.07, "amount": 200}, {"bidder": "B", "yield": 0.071, "amount": 200}]})
    data = r.json()
    assert data["cutoff_yield"] == 0.071 and [x["allotted"] for x in data["allotments"]] == [200, 100]
    assert client.post("/v1/auction", json={"target": 0, "bids": []}).status_code == 422


# ---------------------------------------------------------------- demo
@pytest.mark.slow
def test_demo_end_to_end_writes_all_outputs(tmp_path):
    from bondengine.demo import run_demo

    summary = run_demo(SAMPLE, tmp_path, synthetic_bonds=150, bench_bonds=3000)
    assert summary["invariant_violations"] == 0
    assert summary["sample"] == {"input": 21, "priced": 14, "rejected": 7}
    assert summary["incremental"]["status_identical"]
    assert summary["incremental"]["max_abs_diff_incremental_vs_full"] < 1e-9
    for name in ("report.html", "pricing_results.csv", "synthetic_results.csv", "benchmarks.json",
                 "invariants.json", "audit.json", "summary.json"):
        assert (tmp_path / name).stat().st_size > 0
    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert html.startswith("<!DOCTYPE html>") and "<svg" in html and "FAIL" not in html
    bench = json.loads((tmp_path / "benchmarks.json").read_text())
    assert bench["reference_parity"]["max_rel_diff"] <= 1e-15
    audit = json.loads((tmp_path / "audit.json").read_text())
    assert len(audit["inputs"]["bonds"]["sha256"]) == 64
    assert Path(tmp_path / "pricing_results.csv").read_text().count("\n") == 22
