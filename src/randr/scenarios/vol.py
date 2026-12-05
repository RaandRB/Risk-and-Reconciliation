"""The vol block of the scenarios (decisions S2, M1): PCA of the daily changes of ln w on the stored grids, the scores as factors, the
residual kept for the add-on (part 7), and the scenario grid W0 * exp(shock), repaired when it fails.

The PCA is fitted on the last LOOK days of changes (fhs.pca, fhs.n_components), signs fixed so a component's entries sum positive.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from randr.canonical import derived
from randr.surfaces.grid import GKM, GT, grid_ok, lp_repair

from .fhs import LOOK, n_components, pca


@dataclass
class VolPCA:
    uid: str
    E: np.ndarray            # (125 x npc) loadings of the changes of ln w
    ev: np.ndarray           # explained variance share of every component
    npc: int
    scores: pd.DataFrame     # level of each score on the grid dates (cumulated changes, 0 on the first day), columns vol|uid|k
    resid: pd.DataFrame      # daily change of ln w the components do not carry, date x 125 (the S2 residual, part 7's add-on)
    W0: np.ndarray           # the last day's grid


def vol_pca(uid: str, end=None, look: int = LOOK) -> VolPCA:
    """PCA of one index's stored grids up to `end` (all days when None)."""
    g = derived.read("vol_grid", None, end)
    g = g[g.uid == uid].sort_values("date")
    dts = pd.DatetimeIndex(g.date)
    WH = np.stack([np.array(w).reshape(GKM.shape) for w in g.W])
    dX = np.diff(np.log(WH.reshape(len(WH), -1)), axis=0)
    ev, E = pca(dX[-look:])
    npc = n_components(ev)
    E = E[:, :npc] * np.where(E[:, :npc].sum(0) < 0, -1, 1)
    f = dX @ E
    cols = [f"vol|{uid}|{k}" for k in range(npc)]
    lv = pd.DataFrame(np.vstack([np.zeros(npc), np.cumsum(f, axis=0)]), index=dts, columns=cols)
    return VolPCA(uid, E, ev, npc, lv, pd.DataFrame(dX - f @ E.T, index=dts[1:]), WH[-1])


def scenario_grid(W0, shock) -> tuple[np.ndarray, float]:
    """W0 * exp(shock), repaired when it fails grid_ok (M1). Returns the grid and the largest vol change of the repair (0 when none)."""
    raw = W0 * np.exp(np.asarray(shock).reshape(W0.shape))
    if grid_ok(raw):
        return raw, 0.0
    W = raw
    for _ in range(3):                                   # one pass can leave a grid a hair over the tolerance
        W = lp_repair(W)[0]
        if grid_ok(W):
            break
    return W, float(np.abs(np.sqrt(W / GT[:, None]) - np.sqrt(raw / GT[:, None])).max())
