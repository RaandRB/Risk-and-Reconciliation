"""The factor panel (decisions C6, C8, R5, R6): every quantity a scenario moves, as one daily change per factor, on the union business-day grid.

Factor names carry the shock form: par|<curve>|<tenor, e.g. 5Y> (bp), spot|<index> (log), div|<index>|<year> (log of the dividend points),
fx|FX.EURSEK and fx|FX.USDSEK (log; EURUSD is derived, R5), z|<bond> (bp). The vol grid's ln w is moved through PCA scores (vol.py),
whose columns are added to the panel there. A factor closed on a day carries its move to the next day it prints (R6: its level is
carried forward, so the move of a closed day is zero and the next open day takes both).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from randr.canonical import derived
from randr.canonical import market as canon
from randr.conventions.instruments import SWAPS

ROOT = "data/canonical"
BP = 1e4
FX_SHOCKED = ("FX.EURSEK", "FX.USDSEK")


def levels(start=None, end=None, root=ROOT, as_of=None) -> pd.DataFrame:
    """date x factor, the level of each factor in the unit it is shocked in, on the days it prints (NaN elsewhere)."""
    cols = {}
    q = canon.load(root, "curve_quotes", start=start, end=end, as_of=as_of)
    for cid in SWAPS:
        p = q[q.curve_id == cid].pivot_table(index="date", columns="tenor", values="value")
        for t in p.columns:
            cols[f"par|{cid}|{t}"] = p[t] * BP
    ix = canon.load(root, "index_eod", start=start, end=end, as_of=as_of, columns=["date", "instrument_id", "close"])
    for u, g in ix.groupby("instrument_id"):
        cols[f"spot|{u}"] = np.log(g.set_index("date").close)
    dv = canon.load(root, "implied_dividends", start=start, end=end, as_of=as_of)
    for (u, y), g in dv.groupby(["underlying_id", "year"]):
        cols[f"div|{u}|{y}"] = np.log(g.set_index("date").dividend_points)
    fx = canon.load(root, "fx_eod", start=start, end=end, as_of=as_of)
    fx = fx[fx.source == "fxfeed/spot_snapshot"]
    for p in FX_SHOCKED:
        cols[f"fx|{p}"] = np.log(fx[fx.instrument_id == p].set_index("date").mid)
    z = derived.read("zspread", start, end)
    for b, g in z.groupby("instrument_id"):
        cols[f"z|{b}"] = g.set_index("date").z * BP
    out = pd.DataFrame({k: pd.Series(v.to_numpy(), index=pd.to_datetime(v.index)) for k, v in cols.items()})
    return out.sort_index()


def changes(lv: pd.DataFrame) -> pd.DataFrame:
    """Daily changes on the union of the days any factor printed (R6). A factor is carried forward from its first to its last print and
    is NaN outside, so a bond not yet issued or already redeemed has no change."""
    last = lv.apply(pd.Series.last_valid_index)
    filled = lv.ffill()
    for c in filled:
        filled.loc[filled.index > last[c], c] = np.nan
    return filled.diff().iloc[1:]


def factor_panel(start=None, end=None, root=ROOT, as_of=None) -> pd.DataFrame:
    """date x factor, the daily change of each factor in its shock unit, on the union business-day grid."""
    return changes(levels(start, end, root, as_of))


def kind(name: str) -> str:
    return name.split("|", 1)[0]
