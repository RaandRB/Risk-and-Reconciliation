"""The residual add-on at 97.5% (decisions S2, R2): the part of the vol grid's moves the PCA components do not carry, charged through the nodes' vegas.

A node's vega in SEK per vol point v and its vol sigma give the sensitivity to ln w, g = v / 0.01 * sigma / 2 (d ln w = 2 d sigma / sigma). The residual of a scenario block is
the sum of the residual changes of ln w over its days; its P&L is g . residual, and the add-on is the ES97.5 of those P&Ls under the scenario weights (unfiltered, as the
page's 1% version was). It is added to the headline ES, not netted against it."""
from __future__ import annotations

import numpy as np
import pandas as pd

from randr.surfaces.grid import GT

from .measures import ES_LEVEL, var_es


def node_g(nv: pd.DataFrame, W: dict) -> dict:
    """{uid: g, a 125-vector in the order of the flattened 5 x 25 grid}: SEK per unit of ln w of each node, summed over positions."""
    out = {}
    for u, d in nv.groupby("uid"):
        v = d.groupby(["tenor", "node"]).vega.sum().unstack().reindex(index=range(GT.size)).fillna(0.0).to_numpy()
        sig = np.sqrt(W[u] / GT[:, None])
        out[u] = (v / 0.01 * sig / 2).ravel()
    return out


def residual_pnl(g: dict, resid: dict, days, horizon: int, ends=None) -> np.ndarray:
    """P&L of the residual in each block, which runs from days[i] to ends[i] (both scenario days, the union of every factor's days): resid is
    {uid: date x 125 frame of residual changes of ln w}, and a block takes the rows dated within it, each once. A scenario day on which the
    index has no grid has no row and adds nothing. ends None: the block is `horizon` rows of the index's own dates (a calendar without gaps)."""
    days = pd.DatetimeIndex(days)
    out = np.zeros(len(days))
    for u, gu in g.items():
        R = resid[u]
        c = np.concatenate([np.zeros((1, R.shape[1])), np.cumsum(R.to_numpy(), axis=0)])
        s = np.clip(R.index.searchsorted(days), 0, len(R))
        e = np.minimum(s + horizon, len(R)) if ends is None else R.index.searchsorted(pd.DatetimeIndex(ends), side="right")
        out += (c[e] - c[s]) @ gu
    return out


def addon(g: dict, resid: dict, days, horizon: int, wt, a: float = ES_LEVEL, ends=None) -> float:
    return var_es(residual_pnl(g, resid, days, horizon, ends), wt, a)[1]
