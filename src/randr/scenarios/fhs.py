"""Filtered historical simulation: EWMA volatility, PCA of factor changes and the component-count rule
(95% of variance, at most 8; decision S2), lookback and stress-blend constants (decision R1)."""
from __future__ import annotations

import numpy as np


LAM, RW = 0.94, 250                                 # EWMA decay; rate and equity scenario window in days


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
