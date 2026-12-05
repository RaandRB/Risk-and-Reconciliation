"""Truth tests for native-currency cash accounts, ex-dividend cash, and pricing.book.value (E1)."""
from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from randr.book import Book, Position, load_book, period_flows, position_flows, state, to_sek
from randr.canonical import io as canon_io
from randr.market.market import build_market
from randr.market.snapshot import load_snapshot
from randr.pricing import book as pricing_book


def _write_canon_fixture(root):
    mkt = root / "market"
    mkt.mkdir(parents=True, exist_ok=True)
    dates = pd.bdate_range("2026-05-08", "2026-05-14")
    ix_rows = []
    for d in dates:
        ix_rows.append(dict(date=d, instrument_id="INDEX.SPX", close=5000.0, dividend_points=2.5 if d == pd.Timestamp("2026-05-11") else 0.0, corrected=False, revised=None))
        ix_rows.append(dict(date=d, instrument_id="INDEX.SX5E", close=2200.0 if d == pd.Timestamp("2026-05-13") else 2350.0, dividend_points=0.0, corrected=False, revised=None))
    pd.DataFrame(ix_rows).to_parquet(mkt / "index_eod.parquet", index=False)

    fx_rows = []
    for d in dates:
        fx_rows.append(dict(date=d, instrument_id="FX.EURSEK", source="fxfeed/spot_snapshot", mid=11.0, corrected=False, revised=None))
        fx_rows.append(dict(date=d, instrument_id="FX.USDSEK", source="fxfeed/spot_snapshot", mid=10.0, corrected=False, revised=None))
    pd.DataFrame(fx_rows).to_parquet(mkt / "fx_eod.parquet", index=False)

    rf_rows = []
    for d in pd.date_range("2026-02-01", "2026-05-14", freq="B"):
        rf_rows.append(dict(date=d, index_id="RATE.SWESTR", value=0.036, source="test", corrected=False, revised=None))
        rf_rows.append(dict(date=d, index_id="RATE.ESTR", value=0.018, source="test", corrected=False, revised=None))
        rf_rows.append(dict(date=d, index_id="RATE.SOFR", value=0.054, source="test", corrected=False, revised=None))
        rf_rows.append(dict(date=d, index_id="RATE.STIBOR.3M", value=0.02, source="test", corrected=False, revised=None))
    pd.DataFrame(rf_rows).to_parquet(mkt / "rate_fixings.parquet", index=False)


def test_cash_replay_known_inputs_across_coupon_irs_div_and_expiry(tmp_path):
    _write_canon_fixture(tmp_path)
    d0 = dt.date(2026, 5, 8)
    positions = (
        Position("EQ.SPX", "INDEX", "USD", {"underlying_id": "INDEX.SPX"}, ((d0, 100.0),)),
        Position(
            "BOND.SGB.TEST", "BOND", "SEK",
            {"issuer": "SGB", "coupon": 0.01, "coupon_freq": 1, "issue_date": dt.date(2020, 5, 12), "maturity_date": dt.date(2028, 5, 12), "day_count": "ACT/ACT ICMA", "redemption": 100.0},
            ((d0, 1_000_000.0),),
        ),
        Position(
            "IRS.SEK.TEST", "IRS", "SEK",
            {"ccy": "SEK", "trade_date": dt.date(2026, 2, 11), "effective_date": dt.date(2026, 2, 12), "maturity_date": dt.date(2027, 2, 12), "notional": 10_000_000.0, "pay_fixed": True, "fixed_rate": 0.01, "fixed_freq": 1, "fixed_day_count": "30/360", "float_index_id": "RATE.STIBOR.3M", "float_freq": 4, "float_spread": 0.0},
            ((d0, 1.0),),
        ),
        Position(
            "OPT.SX5E.TEST", "OPT", "EUR",
            {"underlying_id": "INDEX.SX5E", "expiry": dt.date(2026, 5, 13), "strike": 2300.0, "cp": "P", "multiplier": 10.0},
            ((d0, 5.0),),
        ),
    )
    book = Book(inception=d0, nav=100_000_000.0, cash_inception=1_000_000.0, positions=positions)

    # 2026-05-08 -> 2026-05-11 (3 calendar days): SWESTR=3.6%/360=1e-4/day, then SPX ex-div 100 * 2.5 = 250 USD on May 11
    st11 = state(book, dt.date(2026, 5, 11), root=str(tmp_path))
    assert st11.cash["SEK"] == pytest.approx(1_000_000.0 * (1 + 0.036 / 360) ** 3, rel=1e-12)
    assert st11.cash["USD"] == pytest.approx(250.0, rel=1e-12)
    assert st11.cash["EUR"] == 0.0

    # 2026-05-11 -> 2026-05-12 (1 day): SGB coupon 10,000 SEK + IRS 3M floating leg (Feb 12 -> May 12 = 89 days at 0.02)
    st12 = state(book, dt.date(2026, 5, 12), root=str(tmp_path))
    irs_flt = 10_000_000.0 * 0.02 * (89 / 360)
    assert st12.cash["SEK"] == pytest.approx(st11.cash["SEK"] * (1 + 0.036 / 360) + 10_000.0 + irs_flt, rel=1e-12)
    assert st12.cash["USD"] == pytest.approx(250.0 * (1 + 0.054 / 360), rel=1e-12)

    # 2026-05-12 -> 2026-05-13 (1 day): OPT expiry payoff 5 * 10 * (2300 - 2200) = 5,000 EUR
    st13 = state(book, dt.date(2026, 5, 13), root=str(tmp_path))
    assert st13.cash["EUR"] == pytest.approx(5_000.0, rel=1e-12)
    # 2026-05-13 -> 2026-05-14 (1 day): EUR accrues at ESTR 1.8%/360, USD at SOFR 5.4%/360
    st14 = state(book, dt.date(2026, 5, 14), root=str(tmp_path))
    assert st14.cash["EUR"] == pytest.approx(5_000.0 * (1 + 0.018 / 360), rel=1e-12)
    assert st14.cash["USD"] == pytest.approx(st13.cash["USD"] * (1 + 0.054 / 360), rel=1e-12)
    assert period_flows(book, st11, dt.date(2026, 5, 11), dt.date(2026, 5, 12), root=str(tmp_path))["SEK"] == pytest.approx(10_000.0 + irs_flt)


def test_position_flows_per_position_and_nan_close_on_expiry():
    d0, d1, d2 = dt.date(2026, 5, 11), dt.date(2026, 5, 12), dt.date(2026, 5, 13)
    opt = Position(
        "OPT.SX5E.TEST", "OPT", "EUR",
        {"underlying_id": "INDEX.SX5E", "expiry": d2, "strike": 2300.0, "cp": "P", "multiplier": 10.0},
        ((d0, 5.0),),
    )
    bond = Position(
        "BOND.SGB.TEST", "BOND", "SEK",
        {"coupon": 0.01, "coupon_freq": 1, "issue_date": dt.date(2020, 5, 12), "maturity_date": dt.date(2028, 5, 12)},
        ((d0, 1_000_000.0),),
    )
    book = Book(inception=d0, nav=1_000_000.0, cash_inception=0.0, positions=(opt, bond))
    close = pd.DataFrame(
        {"INDEX.SX5E": [2350.0, 2200.0, float("nan")]},
        index=pd.to_datetime([d0, d1, d2]),
    )
    flows = position_flows(book, {}, pd.Timestamp(d0), pd.Timestamp(d2), close, pd.DataFrame())
    by_id = {pid: (d, ccy, amt) for d, pid, ccy, amt in flows}
    assert by_id["BOND.SGB.TEST"] == (d1, "SEK", pytest.approx(10_000.0))
    assert by_id["OPT.SX5E.TEST"] == (d2, "EUR", pytest.approx(5_000.0))


def test_pricing_book_value_prices_native_cash_accounts():
    book = load_book()
    for ccy in ("SEK", "EUR", "USD"):
        assert book.get(f"CASH.{ccy}").ccy == ccy

    snap0 = load_snapshot(book.inception)
    st0 = state(book, book.inception)
    assert st0.cash == pytest.approx({"SEK": book.cash_inception, "EUR": 0.0, "USD": 0.0})
    val0 = pricing_book.value(book, build_market(snap0), st0).set_index("id")
    assert val0.loc["CASH.SEK", "sek"] == pytest.approx(book.cash_inception)
    assert val0.loc["CASH.EUR", "sek"] == 0.0
    assert val0.loc["CASH.USD", "sek"] == 0.0

    # After DBR coupon (Aug 15), OESX expiry (Jun 19), SGB coupon (May 12), and SPX dividends, all 3 cash accounts are active
    d = dt.date(2026, 8, 18)
    snap = load_snapshot(d)
    st = state(book, d)
    assert st.cash["SEK"] > 0 and st.cash["EUR"] > 0 and st.cash["USD"] > 0
    val = pricing_book.value(book, build_market(snap), st).set_index("id")
    for ccy in ("SEK", "EUR", "USD"):
        row = val.loc[f"CASH.{ccy}"]
        assert row.local == pytest.approx(st.cash[ccy])
        assert row.fx == pytest.approx(to_sek(snap.fx, ccy))
        assert row.sek == pytest.approx(st.cash[ccy] * to_sek(snap.fx, ccy))
