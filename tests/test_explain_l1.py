"""Truth tests for Level 1 accounting decomposition (E1, E5, §A2)."""
from __future__ import annotations

import datetime as dt
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from randr.book import Book, Position, State
from randr.conventions.instruments import BondTerms
from randr.curves.bonds import bond_cashflows, dirty
from randr.explain.l1 import assert_l1_reconciles, decompose_day


class _FlatCurve:
    def __init__(self, r: float):
        self.r = r

    def df(self, t):
        t_arr = np.asarray(t, dtype=float)
        res = np.exp(-self.r * t_arr)
        return float(res) if np.ndim(t) == 0 else res


class _FakeMarket:
    def __init__(self, date: dt.date, spots: dict, fx: dict, r_eur: float = 0.0, z_bond: float = 0.0):
        self.date = pd.Timestamp(date)
        self.snap = SimpleNamespace(date=self.date, spots=spots, fx=fx)
        self._ois = {"EUR": _FlatCurve(r_eur)}
        self.z = {"BOND.TEST": z_bond}

    def ois(self, ccy: str):
        return self._ois[ccy]


def test_decompose_day_reproduces_exact_components_and_reconciles():
    d0, d1 = dt.date(2026, 5, 11), dt.date(2026, 5, 12)
    eq = Position(
        "EQ.SPX",
        "INDEX",
        "USD",
        {"underlying_id": "INDEX.SPX"},
        ((d0, 10.0), (d1, -4.0)),
    )
    bond = Position(
        "BOND.TEST",
        "BOND",
        "EUR",
        {
            "coupon": 0.02,
            "coupon_freq": 1,
            "issue_date": dt.date(2024, 5, 12),
            "maturity_date": dt.date(2028, 5, 12),
        },
        ((d0, 1000.0),),
    )
    c_sek = Position("CASH.SEK", "CASH", "SEK", {}, ((d0, 1.0),))
    c_eur = Position("CASH.EUR", "CASH", "EUR", {}, ((d0, 1.0),))
    c_usd = Position("CASH.USD", "CASH", "USD", {}, ((d0, 1.0),))
    book = Book(d0, 0.0, 10000.0, (eq, bond, c_sek, c_eur, c_usd))

    mk0 = _FakeMarket(d0, {"INDEX.SPX": 100.0}, {"FX.USDSEK": 10.0, "FX.EURSEK": 11.0}, r_eur=0.02, z_bond=0.0)
    mk1 = _FakeMarket(d1, {"INDEX.SPX": 105.0}, {"FX.USDSEK": 10.2, "FX.EURSEK": 11.1}, r_eur=0.02, z_bond=0.0)

    r_sek, r_eur, r_usd = 0.015, 0.02, 0.03
    c0 = {"SEK": 10000.0, "EUR": 500.0, "USD": 200.0}
    coupon_eur = 1000.0 / 100.0 * 2.0  # 20.0 EUR
    trade_usd = 4.0 * 105.0            # proceeds of selling 4 shares at 105.0
    c1 = {
        "SEK": c0["SEK"] * (1 + r_sek / 360),
        "EUR": c0["EUR"] * (1 + r_eur / 360) + coupon_eur,
        "USD": c0["USD"] * (1 + r_usd / 360) + trade_usd,
    }
    st0 = State(d0, cash=c0)
    st1 = State(d1, cash=c1)

    df = decompose_day(book, mk0, st0, mk1, st1, ex_div={}).set_index("id")
    nav0 = float(df["nav_prev"].iloc[0])

    # Netting and full reconciliation
    assert df["settle"].sum() == pytest.approx(0.0, abs=1e-14)
    assert df["flow"].sum() == pytest.approx(0.0, abs=1e-14)
    assert df["other"].abs().max() < 1e-14
    assert_l1_reconciles(df, tol=1e-10)

    # EQ.SPX: 10 shares held at d0, 4 sold at 105.0 on d1, USDSEK 10.0 -> 10.2
    assert df.loc["EQ.SPX", "fx"] == pytest.approx(10.0 * 100.0 * (10.2 - 10.0) / nav0, abs=1e-14)
    assert df.loc["EQ.SPX", "price"] == pytest.approx(10.0 * (105.0 - 100.0) * 10.2 / nav0, abs=1e-14)
    assert df.loc["EQ.SPX", "flow"] == pytest.approx(-4.0 * 105.0 * 10.2 / nav0, abs=1e-14)
    assert df.loc["EQ.SPX", "carry"] == pytest.approx(0.0, abs=1e-14)
    assert df.loc["EQ.SPX", "settle"] == pytest.approx(0.0, abs=1e-14)

    # BOND.TEST: coupon settlement of 20 EUR on 2026-05-12, EURSEK 11.0 -> 11.1
    bt = BondTerms(2.0, dt.date(2028, 5, 12), "EUR", 1, dt.date(2024, 5, 12))
    bf0, bf1 = bond_cashflows(bt, d0), bond_cashflows(bt, d1)
    dirty0 = 10.0 * dirty(bf0, mk0.ois("EUR"), 0.0)
    dirty1 = 10.0 * dirty(bf1, mk1.ois("EUR"), 0.0)
    acc0, acc1 = 10.0 * bf0.accrued, 10.0 * bf1.accrued
    cln0, cln1 = dirty0 - acc0, dirty1 - acc1
    assert df.loc["BOND.TEST", "fx"] == pytest.approx(dirty0 * (11.1 - 11.0) / nav0, abs=1e-14)
    assert df.loc["BOND.TEST", "price"] == pytest.approx((cln1 - cln0) * 11.1 / nav0, abs=1e-14)
    assert df.loc["BOND.TEST", "carry"] == pytest.approx((acc1 - acc0 + coupon_eur) * 11.1 / nav0, abs=1e-14)
    assert df.loc["BOND.TEST", "settle"] == pytest.approx(-coupon_eur * 11.1 / nav0, abs=1e-14)

    # CASH accounts: overnight interest in carry, coupon in CASH.EUR settle, trade in CASH.USD flow
    assert df.loc["CASH.SEK", "carry"] == pytest.approx((c0["SEK"] * r_sek / 360) * 1.0 / nav0, abs=1e-14)
    assert df.loc["CASH.EUR", "carry"] == pytest.approx((c0["EUR"] * r_eur / 360) * 11.1 / nav0, abs=1e-14)
    assert df.loc["CASH.EUR", "settle"] == pytest.approx(coupon_eur * 11.1 / nav0, abs=1e-14)
    assert df.loc["CASH.USD", "carry"] == pytest.approx((c0["USD"] * r_usd / 360) * 10.2 / nav0, abs=1e-14)
    assert df.loc["CASH.USD", "flow"] == pytest.approx(trade_usd * 10.2 / nav0, abs=1e-14)


def test_settled_by_position_reads_index_trade_cash_from_close_on_d_lot():
    from randr.explain.l1 import _settled_by_position

    d0, d_lot, d1 = dt.date(2026, 5, 11), dt.date(2026, 5, 12), dt.date(2026, 5, 13)
    eq = Position("EQ.SPX", "INDEX", "USD", {"underlying_id": "INDEX.SPX"}, ((d0, 10.0), (d_lot, -4.0)))
    book = Book(d0, 0.0, 10000.0, (eq,))
    close = pd.DataFrame(
        {"INDEX.SPX": [100.0, 104.0, 108.0]},
        index=pd.to_datetime([d0, d_lot, d1]),
    )
    settled, trade_cash = _settled_by_position(
        book, pd.Timestamp(d0), pd.Timestamp(d1), {"INDEX.SPX": 108.0}, {}, ex_div={}, div_pts=pd.DataFrame(), close=close
    )
    assert settled == {}
    assert trade_cash["EQ.SPX"] == pytest.approx(-4.0 * 104.0)


@pytest.mark.slow
def test_stored_explain_l1_reconciles_and_links_across_window():
    from randr.canonical import derived
    from randr.explain.linking import link_period

    df = derived.read("explain_l1")
    assert len(df) > 0
    assert_l1_reconciles(df, tol=1e-10)
    assert df.groupby("date")["settle"].sum().abs().max() < 1e-12
    assert df.groupby("date")["flow"].sum().abs().max() < 1e-12

    daily_r = df.groupby("date", sort=True)["contrib"].sum().to_numpy()
    R = float(np.prod(1.0 + daily_r) - 1.0)
    linked = link_period(df, "id")
    assert linked["contrib"].sum() == pytest.approx(R, abs=1e-12)
    nav0 = float(df.sort_values("date").groupby("date", sort=True)["nav_prev"].first().iloc[0])
    navT = float(df.sort_values("date").groupby("date", sort=True)["nav"].last().iloc[-1])
    assert linked["pnl_sek"].sum() == pytest.approx(navT - nav0, abs=1e-4)
