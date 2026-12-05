"""Euler contributions to ES97.5 (decision R3): each position's weighted mean P&L over the weighted tail of the total P&L.

ES is a weighted mean of the total P&L over the tail, so it is linear in the positions' P&L and the contributions sum to it exactly. They are
grouped by position, by contract type and by currency.
"""
from __future__ import annotations

import pandas as pd

from .measures import ES_LEVEL, tail_weights


def euler(pnl: pd.DataFrame, wt, a: float = ES_LEVEL) -> pd.Series:
    """Contribution of each column of the scenario x position P&L matrix to the ES at level a (positive = loss). Sums to the ES of the row sums."""
    k = tail_weights(pnl.sum(axis=1).to_numpy(), wt, a)
    return pd.Series(-(k @ pnl.to_numpy()) / a, index=pnl.columns)


def grouped(contrib: pd.Series, book) -> pd.DataFrame:
    """Contributions by position, type and currency: a frame with one row per position and the group labels, plus the three group sums."""
    meta = {p.id: (p.type, p.ccy) for p in book.positions}
    df = pd.DataFrame(dict(contrib=contrib), index=contrib.index)
    df["type"] = [meta[i][0] for i in df.index]
    df["ccy"] = [meta[i][1] for i in df.index]
    return df


def by(df: pd.DataFrame, key: str) -> pd.Series:
    return df.groupby(key).contrib.sum()
