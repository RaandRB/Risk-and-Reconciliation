"""Filtered historical simulation: EWMA volatility, PCA of factor changes and the component-count rule
(95% of variance, at most 8; decision S2), lookback and stress-blend constants (decision R1)."""
from __future__ import annotations

import numpy as np
import pandas as pd


LAM = 0.94                                          # EWMA decay


def ewma_sigma(dx, lam=LAM, warm=60):
    """Forecast sigma for each day (uses changes up to the day before) and the forecast for tomorrow."""
    dx = np.asarray(dx, float)
    s2 = np.empty(len(dx) + 1)
    s2[0] = np.nanmean(dx[:warm] ** 2)
    for i, d in enumerate(dx):
        s2[i + 1] = lam * s2[i] + (1 - lam) * (d * d if np.isfinite(d) else s2[i])
    return np.sqrt(s2[:-1]), np.sqrt(s2[-1])


def pca(X):
    X = X - X.mean(0)
    val, vec = np.linalg.eigh(np.cov(X, rowvar=False))
    o = np.argsort(val)[::-1]
    return val[o] / val.sum(), vec[:, o]


VAR_TARGET, NPC_MAX, LOOK, WARM, STRESS_W, BLEND = 0.95, 8, 1000, 60, 250, 0.25   # keep PCA scores until they explain 95% of daily variance, at most 8


def n_components(ev):
    return min(NPC_MAX, int(np.searchsorted(np.cumsum(ev), VAR_TARGET - 1e-12) + 1))


FLOOR_Q = 0.25                                     # EWMA vol floor (quantile of the path)


def stress_window(atm, w=STRESS_W):
    """(first day, last day) of the w days ending where the rolling mean of the ATM vol is highest (R1: the stress window).
    atm: Series of a vol level indexed by date; a day's change belongs to the window when its date is inside it."""
    m = atm.rolling(w).mean()
    i = int(np.nanargmax(m.values))
    return atm.index[i - w + 1], atm.index[i]


def filter_panel(dx, lam=LAM, floor_q=FLOOR_Q, look=LOOK):
    """Floored EWMA filter of every column of dx (DataFrame, date x factor). Returns (z, sig_T, flo): z = dx / floored sigma of that day
    (NaN where the factor has no change), sig_T the EWMA forecast for tomorrow (not floored), flo the floor, the floor_q quantile of
    the sigma path over the last `look` days. A factor is filtered from its own first change."""
    z = pd.DataFrame(np.nan, index=dx.index, columns=dx.columns)
    sig_T, flo = pd.Series(np.nan, index=dx.columns), pd.Series(np.nan, index=dx.columns)
    for c in dx:
        s = dx[c].dropna()
        if len(s) < 2:
            continue
        path, sig_T[c] = ewma_sigma(s.values, lam, warm=min(WARM, len(s)))
        flo[c] = np.quantile(path[-look:], floor_q)
        z[c] = (s / np.maximum(path, flo[c])).reindex(dx.index)
    return z, sig_T, flo


def scenario_blocks(dates, horizon=1, stress=None, look=LOOK, blend=BLEND):
    """The overlapping blocks of `horizon` consecutive days (R1, R9): those starting in the last `look` days with the block inside the
    data, and those lying inside the stress window (first, last day), the stress set at weight `blend`. Returns (starts, weights, is_stress),
    starts being positions in dates. A 1-day block is one day."""
    n = len(dates)
    f = np.arange(max(n - look, 0), n - horizon + 1)
    s = np.array([], int)
    if stress is not None:
        i0 = int(dates.searchsorted(stress[0]))
        i1 = int(dates.searchsorted(stress[1], side="right")) - 1
        s = np.arange(i0, i1 - horizon + 2)
    starts = np.r_[f, s]
    w = np.r_[np.full(len(f), (1 - blend if len(s) else 1) / len(f)), np.full(len(s), blend / len(s) if len(s) else 0)]
    return starts, w, np.r_[np.zeros(len(f), bool), np.ones(len(s), bool)]


def block_shock(z, starts, horizon, sig_T, flo, lam=LAM):
    """Sum of the rescaled days of each block along the EWMA vol path (R9): sigma_{T+1} = sigma_T and after each day
    sigma^2 <- lam sigma^2 + (1-lam)(z sigma)^2, the floor applied to the sigma used. z: array (days x factors), NaN read as 0;
    returns (blocks x factors)."""
    z = np.nan_to_num(np.asarray(z, float))
    s2 = np.tile(np.nan_to_num(np.asarray(sig_T, float)) ** 2, (len(starts), 1))
    flo = np.nan_to_num(np.asarray(flo, float))
    out = np.zeros_like(s2)
    for j in range(horizon):
        sg = np.maximum(np.sqrt(s2), flo)
        dx = z[starts + j] * sg
        out += dx
        s2 = lam * sg**2 + (1 - lam) * dx**2
    return out
