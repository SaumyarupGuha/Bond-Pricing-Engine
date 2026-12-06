"""Term-sheet validation/parsing, schedule generation and cash-flow construction."""

import json
from datetime import date

import pytest

from bondengine.calendar import register_calendar_file
from bondengine.cashflows import build_cashflows, outstanding_after
from bondengine.conventions import BusinessDayConvention as BDC
from bondengine.conventions import DayCount
from bondengine.errors import InvalidTermSheet, UnsupportedConvention
from bondengine.schedule import generate_schedule
from bondengine.termsheet import BondSpec, termsheet_from_mapping

D = date


def spec(**kw) -> BondSpec:
    base = dict(bond_id="T", issue_date=D(2024, 1, 15), maturity_date=D(2026, 1, 15), coupon_rate=0.07,
                frequency=2, day_count=DayCount.ACT_ACT_ICMA, calendar="NULL")
    base.update(kw)
    return BondSpec(**base)


# ---------------------------------------------------------------- validation
@pytest.mark.parametrize(
    "kw,fragment",
    [
        (dict(bond_id=""), "bond_id"),
        (dict(maturity_date=D(2023, 1, 1)), "after issue"),
        (dict(maturity_date=D(2130, 1, 15)), "tenor"),
        (dict(coupon_rate=-0.01), "coupon_rate"),
        (dict(coupon_rate=float("nan")), "coupon_rate"),
        (dict(coupon_rate=True), "coupon_rate"),
        (dict(frequency=3), "frequency"),
        (dict(settlement_lag=11), "settlement_lag"),
        (dict(redemption_pct=0.0), "redemption_pct"),
        (dict(ex_coupon_days=40), "ex_coupon_days"),
        (dict(first_coupon_date=D(2027, 1, 1)), "first_coupon_date"),
        (dict(penultimate_coupon_date=D(2023, 1, 1)), "penultimate"),
        (dict(amortization=((D(2025, 1, 15), 0.6), (D(2025, 7, 15), 0.5))), "sum"),
        (dict(amortization=((D(2025, 1, 15), -0.1),)), "amortization"),
        (dict(amortization=((D(2025, 1, 15), 0.1), (D(2025, 1, 15), 0.1))), "duplicate"),
        (dict(call_schedule=((D(2027, 1, 15), 100.0),)), "call_schedule"),
        (dict(call_schedule=((D(2025, 1, 15), 250.0),)), "call_schedule"),
        (dict(amortization=("junk",)), "entries"),
        (dict(calendar=5), "calendar"),
        (dict(curve_id="  "), "curve_id"),
    ],
)
def test_invalid_term_sheets_are_rejected(kw, fragment):
    with pytest.raises(InvalidTermSheet, match=fragment):
        spec(**kw)


def test_unknown_calendar_is_typed_error():
    with pytest.raises(UnsupportedConvention):
        spec(calendar="ATLANTIS")


def test_yield_day_count_defaults():
    assert spec(day_count=DayCount.ACT_365F).yield_day_count is DayCount.ACT_ACT_ICMA
    assert spec(day_count=DayCount.THIRTY_360).yield_day_count is DayCount.THIRTY_360
    assert spec(day_count=DayCount.ACT_360, yield_day_count=DayCount.ACT_365F).yield_day_count is DayCount.ACT_365F


def test_spec_hash_is_content_based_and_order_independent():
    a = spec(amortization=((D(2025, 1, 15), 0.1), (D(2025, 7, 15), 0.2)))
    b = spec(amortization=((D(2025, 7, 15), 0.2), (D(2025, 1, 15), 0.1)))
    assert a.spec_hash == b.spec_hash and a == b
    assert spec(coupon_rate=0.0701).spec_hash != a.spec_hash


def test_parsing_from_csv_like_mapping():
    row = {
        "Bond_ID": " X1 ", "issue_date": "2024-01-15", "maturity_date": "2026-01-15", "coupon_rate": "0.07",
        "frequency": "Semiannual", "day_count": "Actual/Actual (ICMA)", "bdc": "MF", "calendar": "in",
        "settlement_lag": "2", "end_of_month": "yes", "ex_coupon_days": "5", "redemption_pct": "",
        "amortization": "2025-01-15:0.25; 2025-07-15:0.25", "call_schedule": [["2025-07-15", 101]],
        "curve_id": "GSEC", "yield_day_count": "",
    }
    s = termsheet_from_mapping(row)
    assert s.bond_id == "X1" and s.frequency == 2 and s.business_day_convention is BDC.MODIFIED_FOLLOWING
    assert s.calendar == "IN" and s.settlement_lag == 2 and s.end_of_month and s.ex_coupon_days == 5
    assert s.amortization == ((D(2025, 1, 15), 0.25), (D(2025, 7, 15), 0.25))
    assert s.call_schedule == ((D(2025, 7, 15), 101.0),) and s.redemption_pct == 100.0
    assert termsheet_from_mapping(s.to_mapping()) == s  # serialisation round trip
    json.dumps(s.to_mapping())


@pytest.mark.parametrize(
    "patch",
    [
        {"coupon_rate": ""},
        {"coupon_rate": "abc"},
        {"issue_date": "2024-13-45"},
        {"settlement_lag": "1.5"},
        {"end_of_month": "maybe"},
        {"amortization": "2025-01-15"},
        {"amortization": "notadate:0.1"},
        {"coupon_rate": "inf"},
    ],
)
def test_parsing_errors_are_typed(patch):
    row = {"bond_id": "X", "issue_date": "2024-01-15", "maturity_date": "2026-01-15", "coupon_rate": "0.07",
           "frequency": "2", "day_count": "30/360"}
    row.update(patch)
    with pytest.raises(InvalidTermSheet):
        termsheet_from_mapping(row)


# ---------------------------------------------------------------- schedules
def test_regular_backward_schedule():
    p = generate_schedule(spec())
    assert [x.acc_end for x in p] == [D(2024, 7, 15), D(2025, 1, 15), D(2025, 7, 15), D(2026, 1, 15)]
    assert all(x.regular and (x.ref_start, x.ref_end) == (x.acc_start, x.acc_end) for x in p)


def test_short_front_stub():
    p = generate_schedule(spec(issue_date=D(2024, 3, 1)))
    assert p[0].acc_start == D(2024, 3, 1) and p[0].acc_end == D(2024, 7, 15) and not p[0].regular
    assert (p[0].ref_start, p[0].ref_end) == (D(2024, 1, 15), D(2024, 7, 15))
    assert all(x.regular for x in p[1:])


def test_long_front_stub_with_first_coupon_date():
    p = generate_schedule(spec(issue_date=D(2023, 11, 1), first_coupon_date=D(2024, 7, 15)))
    assert (p[0].acc_start, p[0].acc_end) == (D(2023, 11, 1), D(2024, 7, 15)) and not p[0].regular
    assert (p[0].ref_start, p[0].ref_end) == (D(2024, 1, 15), D(2024, 7, 15))


def test_back_stub_with_penultimate_date():
    p = generate_schedule(spec(maturity_date=D(2025, 10, 31), penultimate_coupon_date=D(2025, 7, 15)))
    assert (p[-1].acc_start, p[-1].acc_end) == (D(2025, 7, 15), D(2025, 10, 31)) and not p[-1].regular
    assert (p[-1].ref_start, p[-1].ref_end) == (D(2025, 7, 15), D(2026, 1, 15))
    assert all(x.regular for x in p[:-1])


def test_front_and_back_stubs_together():
    p = generate_schedule(spec(issue_date=D(2023, 12, 1), first_coupon_date=D(2024, 7, 15),
                               penultimate_coupon_date=D(2025, 7, 15), maturity_date=D(2025, 11, 30)))
    assert not p[0].regular and not p[-1].regular and all(x.regular for x in p[1:-1])


def test_end_of_month_rule():
    eom = generate_schedule(spec(issue_date=D(2024, 8, 31), maturity_date=D(2026, 2, 28), end_of_month=True))
    assert [x.acc_end for x in eom] == [D(2025, 2, 28), D(2025, 8, 31), D(2026, 2, 28)]
    plain = generate_schedule(spec(issue_date=D(2024, 8, 28), maturity_date=D(2026, 2, 28)))
    assert [x.acc_end for x in plain] == [D(2025, 2, 28), D(2025, 8, 28), D(2026, 2, 28)]


def test_off_cycle_stub_dates_rejected():
    with pytest.raises(InvalidTermSheet, match="cycle"):
        generate_schedule(spec(issue_date=D(2023, 11, 1), first_coupon_date=D(2024, 6, 1)))
    with pytest.raises(InvalidTermSheet, match="cycle"):
        generate_schedule(spec(penultimate_coupon_date=D(2025, 6, 1)))


def test_payment_dates_are_adjusted_but_accrual_dates_are_not():
    # 2025-03-15 is a Saturday
    p = generate_schedule(spec(issue_date=D(2024, 9, 15), maturity_date=D(2026, 3, 15), calendar="WEEKENDS"))
    sat = next(x for x in p if x.acc_end == D(2025, 3, 15))
    assert sat.pay_date == D(2025, 3, 17)
    nxt = p[p.index(sat) + 1]
    assert nxt.acc_start == D(2025, 3, 15)  # accrual keeps the scheduled date


def test_payment_date_collapse_is_detected(tmp_path):
    hol = [f"2030-{m:02d}-{d:02d}" for m, n in ((2, 28), (3, 20)) for d in range(1, n + 1)]
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"name": "BLACKOUT", "weekend": [], "holidays": hol}))
    register_calendar_file(path)
    with pytest.raises(InvalidTermSheet, match="collapse"):
        generate_schedule(spec(issue_date=D(2029, 12, 15), maturity_date=D(2030, 6, 15), frequency=12,
                               calendar="BLACKOUT"))


# ---------------------------------------------------------------- cash flows
def test_regular_coupons_are_exact():
    flows = build_cashflows(spec())
    assert [f.accrual_fraction for f in flows] == [0.5] * 4  # exactly 1/f for regular ICMA periods
    assert all(abs(f.coupon - 3.5) < 1e-12 for f in flows)  # 0.07 itself is not exact in binary
    assert flows[-1].principal == 100.0 and sum(f.principal for f in flows) == 100.0


def test_act365f_coupons_vary_with_days():
    flows = build_cashflows(spec(day_count=DayCount.ACT_365F, frequency=4))
    for f in flows:
        days = (f.period.acc_end - f.period.acc_start).days
        assert f.coupon == pytest.approx(100 * 0.07 * days / 365, abs=1e-12)


def test_amortization_reduces_notional_and_coupon():
    s = spec(amortization=((D(2025, 1, 15), 0.25), (D(2025, 7, 15), 0.25)), redemption_pct=101.0)
    flows = build_cashflows(s)
    assert [f.notional for f in flows] == [100.0, 100.0, 75.0, 50.0]
    assert [f.principal for f in flows] == [0.0, 25.0, 25.0, 50.0 * 1.01]
    assert flows[2].coupon == pytest.approx(75.0 * 0.035)
    assert outstanding_after(flows, D(2025, 3, 1)) == 75.0 and outstanding_after(flows, D(2027, 1, 1)) == 0.0


def test_amortization_and_call_dates_must_be_coupon_dates():
    with pytest.raises(InvalidTermSheet, match="amortization date"):
        build_cashflows(spec(amortization=((D(2025, 2, 1), 0.1),)))
    with pytest.raises(InvalidTermSheet, match="call date"):
        build_cashflows(spec(call_schedule=((D(2025, 2, 1), 100.0),)))
