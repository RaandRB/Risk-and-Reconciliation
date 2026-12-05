"""The path state of the book on day t (B1, E1): what an instantaneous scenario keeps fixed while the market moves.

* knocked: barrier id -> True once a daily close was at or beyond the barrier from the trade date (monitoring starts at inception, not before)
* var: swap id -> (sum of squared daily log returns, number of observations) from the start date to min(t, expiry)
* fixings: rate index id -> Series of published values by date (for the floating period in progress)
* fx0: SEK per unit of currency on the inception date (the composite basket's initial fixing)
* cash: native-currency balances {"SEK": ..., "EUR": ..., "USD": ...} on t: opening balance (SEK = cash_inception, EUR/USD = 0),
  daily overnight interest at SWESTR/ESTR/SOFR (ACT/360), scripted index trades, daily index ex-dividend cash, bond coupons/redemptions,
  net IRS payments, and listed option expiry settlements.
  A day before the book's inception loads the market data up to the inception, so the state is the one the book has on its first day.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from randr.canonical import market as canon
from randr.conventions.daycount import yf
from randr.conventions.instruments import BondTerms, irs_periods
from randr.curves.bonds import bond_cashflows

from .book import Book
from .fx import to_sek

ROOT = "data/canonical"
ON = {"SEK": "RATE.SWESTR", "EUR": "RATE.ESTR", "USD": "RATE.SOFR"}


@dataclass
class State:
    date: dt.date
    knocked: dict = field(default_factory=dict)
    var: dict = field(default_factory=dict)
    fixings: dict = field(default_factory=dict)
    fx0: dict = field(default_factory=dict)
    cash: dict[str, float] = field(default_factory=lambda: {ccy: 0.0 for ccy in ON})


def _fx_table(root, start, end, as_of) -> pd.DataFrame:
    f = canon.load(root, "fx_eod", start=start, end=end, as_of=as_of)
    f = f[f.source == "fxfeed/spot_snapshot"]
    return f.pivot_table(index="date", columns="instrument_id", values="mid").sort_index().ffill()


def position_flows(
    book: Book,
    fixings: dict,
    t: pd.Timestamp,
    t_next: pd.Timestamp,
    close: pd.DataFrame,
    div_pts: pd.DataFrame,
    spots: dict | None = None,
    ex_div: dict[str, float] | None = None,
) -> list[tuple[dt.date, str, str, float]]:
    """Native-currency settlement flows per position in (t, t_next] as (date, pos_id, ccy, amount)."""
    flows: list[tuple[dt.date, str, str, float]] = []
    if t >= t_next:
        return flows

    def add(d: dt.date, pid: str, ccy: str, amt: float) -> None:
        if amt:
            flows.append((d, pid, ccy, float(amt)))

    t_d, tn_d = t.date(), t_next.date()
    for p in book.positions:
        tm = p.terms
        if p.type == "BOND":
            bt = BondTerms(tm["coupon"] * 100, tm["maturity_date"], p.ccy, tm.get("coupon_freq", 1), tm.get("issue_date"))
            bf_t, bf_n = bond_cashflows(bt, t_d), bond_cashflows(bt, tn_d)
            k = len(bf_t.amount) - len(bf_n.amount)
            for tau, amt in zip(bf_t.t[:k], bf_t.amount[:k]):
                d_pay = t_d + dt.timedelta(days=round(float(tau) * 365))
                q = p.qty(d_pay - dt.timedelta(days=1))
                add(d_pay, p.id, p.ccy, q / 100.0 * float(amt))
        elif p.type == "IRS":
            tm_c = dict(tm, ccy=p.ccy)
            fix = fixings[tm["float_index_id"]]
            _, fixed, flt = irs_periods(tm_c)
            sign = 1.0 if tm["pay_fixed"] else -1.0
            for s, e in fixed:
                if t_d < e <= tn_d:
                    q = p.qty(e - dt.timedelta(days=1))
                    add(e, p.id, p.ccy, -q * tm["notional"] * sign * tm["fixed_rate"] * yf(s, e, tm["fixed_day_count"]))
            for s, e in flt:
                if t_d < e <= tn_d:
                    q = p.qty(e - dt.timedelta(days=1))
                    rate = float(fix.loc[:np.datetime64(s)].iloc[-1]) + tm["float_spread"]
                    add(e, p.id, p.ccy, q * tm["notional"] * sign * rate * yf(s, e, "ACT/360"))
        elif p.type == "INDEX":
            u = tm["underlying_id"]
            if ex_div is not None:
                dp = ex_div.get(u, 0.0)
                if dp:
                    q = p.qty(tn_d - dt.timedelta(days=1))
                    add(tn_d, p.id, p.ccy, q * float(dp))
            elif u in div_pts.columns:
                s = div_pts[u].loc[(div_pts.index > t) & (div_pts.index <= t_next)].dropna()
                for d_ex, dp in s.items():
                    if dp:
                        q = p.qty(d_ex.date() - dt.timedelta(days=1))
                        add(d_ex.date(), p.id, p.ccy, q * float(dp))
        elif p.type == "OPT":
            e = pd.Timestamp(tm["expiry"])
            if t < e <= t_next:
                qe = p.qty(e.date())
                if qe:
                    u = tm["underlying_id"]
                    if u in close.columns and len(close[u].loc[:e].dropna()):
                        S = float(close[u].loc[:e].dropna().iloc[-1])
                    elif spots is not None and u in spots:
                        S = float(spots[u])
                    else:
                        S = float(close[u].loc[:e].dropna().iloc[-1])
                    pay = max(tm["strike"] - S, 0.0) if tm["cp"] == "P" else max(S - tm["strike"], 0.0)
                    add(e.date(), p.id, p.ccy, qe * tm["multiplier"] * pay)
    return flows


def _flows_by_date(
    book: Book,
    fixings: dict,
    t: pd.Timestamp,
    t_next: pd.Timestamp,
    close: pd.DataFrame,
    div_pts: pd.DataFrame,
) -> dict[tuple[dt.date, str], float]:
    """Native-currency settlement flows in (t, t_next]: bond coupons/redemptions, net IRS payments, option expiries, and index ex-dividends."""
    flows: dict[tuple[dt.date, str], float] = {}
    for d, _, ccy, amt in position_flows(book, fixings, t, t_next, close, div_pts):
        flows[(d, ccy)] = flows.get((d, ccy), 0.0) + amt
    return flows


def period_flows(book: Book, st: State, t, t_next, root: str = ROOT, as_of=None) -> dict[str, float]:
    """Native-currency coupon, IRS, option expiry, and index ex-dividend flows in (t, t_next]."""
    t, t_next = pd.Timestamp(t).normalize(), pd.Timestamp(t_next).normalize()
    out = {ccy: 0.0 for ccy in ON}
    if t >= t_next:
        return out
    if book.of_type("INDEX", "OPT"):
        ix = canon.load(root, "index_eod", start=t - pd.Timedelta(days=10), end=t_next, as_of=as_of)
        close = ix.pivot_table(index="date", columns="instrument_id", values="close").sort_index()
        div_pts = ix.pivot_table(index="date", columns="instrument_id", values="dividend_points").sort_index()
    else:
        close = pd.DataFrame()
        div_pts = pd.DataFrame()
    for (_, ccy), amt in _flows_by_date(book, st.fixings, t, t_next, close, div_pts).items():
        out[ccy] = out.get(ccy, 0.0) + amt
    return out


def state(book: Book, t, root: str = ROOT, as_of=None) -> State:
    t = pd.Timestamp(t).normalize()
    t0 = pd.Timestamp(book.inception)
    pad = t0 - pd.Timedelta(days=10)
    end = max(t, t0)                                           # a day before the inception still needs the inception day's FX (the composite's initial fixing)
    ix = canon.load(root, "index_eod", start=pad, end=end, as_of=as_of)
    close = ix.pivot_table(index="date", columns="instrument_id", values="close").sort_index()
    div_pts = ix.pivot_table(index="date", columns="instrument_id", values="dividend_points").sort_index()
    fxt = _fx_table(root, pad, end, as_of)
    rf = canon.load(root, "rate_fixings", start=t0 - pd.Timedelta(days=200), end=end, as_of=as_of)
    fixings = {i: g.sort_values("date").set_index("date").value for i, g in rf.groupby("index_id")}
    s = State(t.date(), fixings=fixings)
    s.fx0 = {c: to_sek(fxt.loc[:t0].iloc[-1].to_dict(), c) for c in ("SEK", "EUR", "USD")}

    for p in book.of_type("BARRIER"):
        a, b = pd.Timestamp(p.terms["trade_date"]), min(t, pd.Timestamp(p.terms["expiry"]))
        c = close[p.terms["underlying_id"]].loc[a:b].dropna()
        hit = (c <= p.terms["barrier"]) if p.terms["barrier_type"].startswith("down") else (c >= p.terms["barrier"])
        s.knocked[p.id] = bool(hit.any())
    for p in book.of_type("VARSWAP", "VOLSWAP"):
        a, b = pd.Timestamp(p.terms["start_date"]), min(t, pd.Timestamp(p.terms["expiry"]))
        c = close[p.terms["underlying_id"]].loc[a:b].dropna()
        r = np.log(c).diff().dropna()
        s.var[p.id] = (float((r ** 2).sum()), int(len(r)))
    s.cash = _cash(book, t, close, div_pts, fixings)
    return s


def _cash(
    book: Book,
    t: pd.Timestamp,
    close: pd.DataFrame,
    div_pts: pd.DataFrame,
    fixings: dict,
) -> dict[str, float]:
    """Daily replay from the inception date: overnight interest first, then the day's native-currency flows."""
    t0 = pd.Timestamp(book.inception)
    flows = _flows_by_date(book, fixings, t0, t, close, div_pts)
    for p in book.positions:
        if p.type == "INDEX":
            for d, q in p.lots[1:]:                                          # the opening lot is in cash_inception
                if t0 < pd.Timestamp(d) <= t:
                    px = float(close[p.terms["underlying_id"]].loc[:pd.Timestamp(d)].dropna().iloc[-1])
                    flows[(d, p.ccy)] = flows.get((d, p.ccy), 0.0) - q * px
    cash = {ccy: (book.cash_inception if ccy == "SEK" else 0.0) for ccy in ON}
    d = t0
    while d < t:
        for ccy, rate_id in ON.items():
            on = fixings.get(rate_id)
            r = float(on.loc[:d].iloc[-1]) if on is not None and len(on.loc[:d]) else 0.0
            cash[ccy] *= 1 + r / 360
        d += pd.Timedelta(days=1)
        d_date = d.date()
        for ccy in ON:
            cash[ccy] += flows.get((d_date, ccy), 0.0)
    return cash
