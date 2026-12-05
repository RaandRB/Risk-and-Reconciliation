"""pricing.book.value: the SEK value of every position of the book on the market's day (B7)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from randr.book import Book, State, to_sek

from . import basket as _basket
from . import bergomi as _bergomi
from . import slv as _slv
from . import instruments as ins
from . import varswap as vs
from .ctx import PricingContext


def _index(terms, market, state, ctx):
    return market.snap.spots[terms["underlying_id"]]


def _cash(terms, market, state, ctx):
    return 1.0


# contract type -> pricer: value per unit of quantity in the instrument's currency (BASKET, in SEK per position)
PRICERS = {
    "INDEX": _index, "CASH": _cash, "BOND": lambda t, m, s, c: ins.bond(t, m, s, c) / 100.0,
    "IRS": ins.irs, "OPT": ins.option, "BARRIER": _slv.barrier, "VARSWAP": vs.variance_swap, "VOLSWAP": _bergomi.vol_swap,
    "BASKET": _basket.basket,
}
# the closed-form values the models replace, kept beside them as the reserve column (B7): per unit of quantity, in the instrument's currency
BENCH = {"BARRIER": ins.barrier, "VOLSWAP": vs.vol_swap}


def value(book: Book, market, st: State, ctx: PricingContext | None = None) -> pd.DataFrame:
    """One row per position: quantity, value in its currency, SEK value, share of NAV. CASH is the state's balance."""
    ctx = ctx or PricingContext()
    t = market.date
    rows = []
    for p in book.positions:
        q = p.qty(t)
        terms = dict(p.terms, id=p.id, ccy=p.ccy)
        bench = np.nan
        if p.type == "CASH":
            local = st.cash.get(p.ccy, 0.0)
            fx = to_sek(market.snap.fx, p.ccy)
        else:
            local = q * PRICERS[p.type](terms, market, st, ctx) if q else 0.0
            fx = to_sek(market.snap.fx, p.ccy)
            if p.type in BENCH and q:
                bench = q * BENCH[p.type](terms, market, st, ctx)
        rows.append(dict(id=p.id, type=p.type, ccy=p.ccy, qty=q, local=float(local), fx=fx, sek=float(local) * fx, bench_local=float(bench)))
    df = pd.DataFrame(rows)
    df["nav_share"] = df.sek / df.sek.sum()
    return df


def nav(book: Book, market, st: State, ctx: PricingContext | None = None) -> float:
    return float(value(book, market, st, ctx).sek.sum())
