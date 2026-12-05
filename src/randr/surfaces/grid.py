"""Sticky-moneyness grid of ln w (5 tenors x 25 nodes, decision S2), its static no-arbitrage check on call prices,
and the smallest vega-weighted repair (decision M1: every failing daily and scenario grid is repaired)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, linprog
from scipy.stats import norm

from randr.surfaces.svi import call_n, otm_n


GT = np.array([1 / 12, 0.25, 0.5, 1.0, 2.0])      # grid tenors


GX = np.arange(-8, 9) * 0.25                        # core nodes in standardised moneyness x = k / (0.2 sqrt T), -2 to 2


NWING, WLO, WHI, WX = 4, 0.6, 1.4, 2.5              # wing nodes per side, out to 60% / 140% of forward (the quoted range) or x = -2.5 / 2.5, whichever is wider


def _grid_row(T):
    s = 0.2 * np.sqrt(T)
    lo, hi = min(np.log(WLO), -WX * s), max(np.log(WHI), WX * s)
    return np.r_[np.linspace(lo, GX[0] * s, NWING + 1)[:-1], GX * s, np.linspace(GX[-1] * s, hi, NWING + 1)[1:]]


GKM = np.array([_grid_row(t) for t in GT])          # node log-moneyness k = ln K/F per tenor row (5 x 25): 17 core nodes plus 4 wing nodes each side


NK = GKM.shape[1]


I0 = NWING + int(np.where(np.isclose(GX, 0))[0][0])  # the ATM node


def grid_constraints():
    """A c <= 0 for no-arbitrage on the grid of undiscounted calls c[j, i] (tenor j, node i); b holds constants."""
    nT, nK = GKM.shape
    rows, b = [], []
    idx = lambda j, i: j * nK + i
    for j in range(nT):
        K = np.exp(GKM[j])
        r = np.zeros(nT * nK); r[idx(j, 0)] = 1 / K[0]           # slope from (0, 1) to node 0 <= slope 0..1  (convexity incl. K = 0)
        r[idx(j, 0)] += 1 / (K[1] - K[0]); r[idx(j, 1)] -= 1 / (K[1] - K[0]); rows.append(r); b.append(1 / K[0])
        for i in range(nK - 1):                                   # decreasing in strike
            r = np.zeros(nT * nK); r[idx(j, i + 1)] = 1; r[idx(j, i)] = -1; rows.append(r); b.append(0.0)
        for i in range(1, nK - 1):                                # convex in strike
            h0, h1 = K[i] - K[i - 1], K[i + 1] - K[i]
            r = np.zeros(nT * nK); r[idx(j, i - 1)] = -1 / h0; r[idx(j, i)] = 1 / h0 + 1 / h1; r[idx(j, i + 1)] = -1 / h1
            rows.append(r); b.append(0.0)
        for i in range(nK):                                       # above intrinsic
            r = np.zeros(nT * nK); r[idx(j, i)] = -1; rows.append(r); b.append(-max(1 - K[i], 0.0))
    for j in range(nT - 1):                                       # calendar: c rises with T at fixed k; the longer row
        for i in range(nK):                                       # is linear between its nodes at the shorter row's k
            k, kn = GKM[j, i], GKM[j + 1]
            m = int(np.clip(np.searchsorted(kn, k) - 1, 0, nK - 2)); a = (k - kn[m]) / (kn[m + 1] - kn[m])
            r = np.zeros(nT * nK); r[idx(j, i)] = 1; r[idx(j + 1, m)] = -(1 - a); r[idx(j + 1, m + 1)] = -a; rows.append(r); b.append(0.0)
    return np.array(rows), np.array(b)


GA, GB = grid_constraints()


def grid_ok(W, tol=1e-10):
    return bool((GA @ call_n(GKM, W).ravel() - GB <= tol).all())


HIGHS = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}     # highs' default 1e-7 leaves a convexity row up to 8e-8 over (coefficients near 25)
MARGIN = 1e-8        # undiscounted call-price units, forward 1


def lp_repair(W):
    """Smallest change that satisfies every grid constraint, measured in vol: L1 of the call-price changes, each divided by its vega
    (a cheap far-wing option would otherwise absorb the whole repair with a huge vol move); back to total variance."""
    c = call_n(GKM, W).ravel()
    n = len(c)
    vega = np.maximum((np.sqrt(GT)[:, None] * norm.pdf(-GKM / np.sqrt(W) + np.sqrt(W) / 2)).ravel(), 1e-6)   # dc/dvol per node
    # the LP is solved with a margin so that the repaired grid passes grid_ok at its own tolerance, not on the solver's edge (highs lands within ~1e-9)
    res = linprog(np.r_[1 / vega, 1 / vega], A_ub=np.hstack([GA, -GA]), b_ub=GB - GA @ c - MARGIN, bounds=[(0, None)] * (2 * n), method="highs", options=HIGHS)
    if res.status != 0:
        res = linprog(np.r_[1 / vega, 1 / vega], A_ub=np.hstack([GA, -GA]), b_ub=GB - GA @ c, bounds=[(0, None)] * (2 * n), method="highs", options=HIGHS)
    c2 = (c + res.x[:n] - res.x[n:]).reshape(W.shape)
    W2 = W.copy()
    for j in range(W.shape[0]):
        for i in range(W.shape[1]):
            if abs(c2[j, i] - c.reshape(W.shape)[j, i]) > 1e-14:
                k = GKM[j, i]                                     # invert the out-of-the-money price (put-call parity): exact in the deep wings
                o = max(c2[j, i] - max(1 - np.exp(k), 0.0), 1e-300)
                lo, hi = 1e-10, 25.0
                with np.errstate(divide="ignore"):
                    W2[j, i] = brentq(lambda w: np.log(otm_n(k, w)) - np.log(o), lo, hi, xtol=1e-14) if otm_n(k, lo) < o < otm_n(k, hi) else (lo if o <= otm_n(k, lo) else hi)
    return W2, float(np.abs(res.x[:n] - res.x[n:]).sum())
