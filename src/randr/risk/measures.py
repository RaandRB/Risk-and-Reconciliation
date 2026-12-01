"""Weighted historical VaR and expected shortfall."""
from __future__ import annotations

import numpy as np


def var_es(pnl, wt, a=0.01):
    o = np.argsort(pnl)
    p, ww = pnl[o], wt[o]
    cw = np.cumsum(ww)
    var = -p[np.searchsorted(cw, a)]
    take = np.minimum(ww, np.maximum(a - (cw - ww), 0))
    return float(var), float(-(take * p).sum() / a)
