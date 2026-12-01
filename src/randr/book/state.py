"""The path state of the book on day t (B1): what an instantaneous scenario keeps fixed while the market moves.

* knocked: barrier id -> True once a daily close was at or beyond the barrier from the trade date (monitoring starts at inception, not before)
* var: swap id -> (sum of squared daily log returns, number of observations) from the start date to min(t, expiry)
* fixings: rate index id -> Series of published values by date (for the floating period in progress)
* fx0: SEK per unit of currency on the inception date (the composite basket's initial fixing)
* cash: SEK balance on t: the opening balance, interest at the overnight rate, proceeds of scripted sales, listed options settled at intrinsic.
  Coupons, swap payments and bond redemptions are not booked to cash here (open: part 8 reconciles NAV).
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from randr.canonical import market as canon

from .book import Book
from .fx import to_sek

ROOT = "data/canonical"
ON = "RATE.SWESTR"


@dataclass
class State:
    date: dt.date
    knocked: dict = field(default_factory=dict)
    var: dict = field(default_factory=dict)
    fixings: dict = field(default_factory=dict)
    fx0: dict = field(default_factory=dict)
    cash: float = 0.0


def _fx_table(root, start, end, as_of) -> pd.DataFrame:
    f = canon.load(root, "fx_eod", start=start, end=end, as_of=as_of)
    f = f[f.source == "fxfeed/spot_snapshot"]
    return f.pivot_table(index="date", columns="instrument_id", values="mid").sort_index().ffill()


def state(book: Book, t, root: str = ROOT, as_of=None) -> State:
    t = pd.Timestamp(t).normalize()
    t0 = pd.Timestamp(book.inception)
    pad = t0 - pd.Timedelta(days=10)
    ix = canon.load(root, "index_eod", start=pad, end=t, as_of=as_of)
    close = ix.pivot_table(index="date", columns="instrument_id", values="close").sort_index()
    fxt = _fx_table(root, pad, t, as_of)
    rf = canon.load(root, "rate_fixings", start=t0 - pd.Timedelta(days=200), end=t, as_of=as_of)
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
    s.cash = _cash(book, t, close, fxt, fixings.get(ON))
    return s


def _cash(book: Book, t: pd.Timestamp, close: pd.DataFrame, fxt: pd.DataFrame, on: pd.Series | None) -> float:
    """Daily replay from the inception date: interest first, then the day's flows."""
    flows: dict = {}
    for p in book.positions:
        if p.type == "INDEX":
            for d, q in p.lots[1:]:                                          # the opening lot is in cash_inception
                flows[d] = flows.get(d, 0.0) - q * close[p.terms["underlying_id"]].loc[:pd.Timestamp(d)].iloc[-1] * to_sek(fxt.loc[:pd.Timestamp(d)].iloc[-1].to_dict(), p.ccy)
        if p.type == "OPT":
            e = p.terms["expiry"]
            if pd.Timestamp(e) <= t and p.qty(e) != 0:
                S = close[p.terms["underlying_id"]].loc[:pd.Timestamp(e)].iloc[-1]
                pay = max(p.terms["strike"] - S, 0.0) if p.terms["cp"] == "P" else max(S - p.terms["strike"], 0.0)
                flows[e] = flows.get(e, 0.0) + p.qty(e) * p.terms["multiplier"] * pay * to_sek(fxt.loc[:pd.Timestamp(e)].iloc[-1].to_dict(), p.ccy)
    cash = book.cash_inception
    d = pd.Timestamp(book.inception)
    while d < t:
        r = float(on.loc[:d].iloc[-1]) if on is not None and len(on.loc[:d]) else 0.0
        cash *= 1 + r / 360
        d += pd.Timedelta(days=1)
        cash += flows.get(d.date(), 0.0)
    return cash
