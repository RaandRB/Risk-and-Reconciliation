"""Weighted historical VaR and expected shortfall (decision R3: ES97.5 is the headline, VaR99 stands beside it because the backtest tests it).

All take a P&L vector (SEK, losses negative) and scenario weights that sum to one. The tail of level a is the worst scenarios up to weight a; the one
that straddles the edge counts only for the part that fits, so ES is the weighted mean of the tail and every contribution is linear in the P&L.
"""
from __future__ import annotations

import numpy as np

ES_LEVEL, VAR_LEVEL = 0.025, 0.01


def tail_weights(pnl, wt, a: float) -> np.ndarray:
    """Weight of each scenario in the worst-a tail (sums to a), in the order of pnl."""
    pnl, wt = np.asarray(pnl, float), np.asarray(wt, float)
    o = np.argsort(pnl, kind="stable")
    cw = np.cumsum(wt[o])
    take = np.minimum(wt[o], np.maximum(a - (cw - wt[o]), 0.0))
    out = np.empty_like(take)
    out[o] = take
    return out


def var_es(pnl, wt, a=0.01):
    """(VaR, ES) at level a as positive losses: VaR the P&L at the a-quantile, ES the weighted mean of the worst-a tail."""
    pnl, wt = np.asarray(pnl, float), np.asarray(wt, float)
    o = np.argsort(pnl, kind="stable")
    p, ww = pnl[o], wt[o]
    cw = np.cumsum(ww)
    var = -p[min(np.searchsorted(cw, a), len(p) - 1)]
    return float(var), float(-(tail_weights(pnl, wt, a) * pnl).sum() / a)


def headline(pnl, wt) -> dict:
    """ES97.5, VaR99, ES99 and the ratio R3 watches (ES97.5 / ES99: on a short-tail book it can sit below 1)."""
    v99, e99 = var_es(pnl, wt, VAR_LEVEL)
    _, e975 = var_es(pnl, wt, ES_LEVEL)
    return dict(es975=e975, var99=v99, es99=e99, ratio=e975 / e99)


def bootstrap_rel_se(pnl, wt, n: int = 400, seed: int = 0) -> dict:
    """Sampling steadiness of each measure: draw len(pnl) scenarios with replacement in proportion to their weights (equal weights after the draw),
    recompute, and report std/mean over n draws. A measure that averages more scenarios (ES97.5) should show the smaller number."""
    pnl, wt = np.asarray(pnl, float), np.asarray(wt, float)
    rng = np.random.default_rng(seed)
    N = len(pnl)
    res = []
    for _ in range(n):
        s = pnl[rng.choice(N, N, p=wt / wt.sum())]
        e = np.full(N, 1.0 / N)
        res.append((var_es(s, e, VAR_LEVEL)[0], var_es(s, e, ES_LEVEL)[1], var_es(s, e, VAR_LEVEL)[1]))
    r = np.array(res)
    return dict(zip(("var99", "es975", "es99"), (r.std(0) / r.mean(0)).tolist()))


def jitter(x) -> float:
    """Day-over-day jitter of a measure series: the mean absolute relative change from one day to the next."""
    x = np.asarray(x, float)
    return float(np.mean(np.abs(x[1:] / x[:-1] - 1.0)))
