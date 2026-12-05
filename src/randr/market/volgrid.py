"""The daily vol grid (decisions S1, S4, M1): SVI-JW on the vendor quotes of a day, read onto the standard grid, checked, repaired.

The vendor quotes are implied vols at K/S (moneyness) and 9 tenors; the fit is in k = ln K/F with the day's forward, so the grid
sits on the same forward the pricers use. The fit is a function of the day's quotes alone (no warm start from the day before), so
a day computed alone and a day computed in a batch agree.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from randr.forwards.equity import forward
from randr.surfaces.grid import GKM, GT, grid_ok, lp_repair
from randr.surfaces.svi import fit_svi_jw, quote_arb, svi_w

from .snapshot import INDEX_CCY, Snapshot


def day_grid(snap: Snapshot, uid: str, vs: pd.DataFrame, ois) -> dict:
    """One index on one day. vs: that day's vendor rows of uid. Returns W (repaired grid), the SVI fit, the checks and timings."""
    Ts = np.sort(vs.tenor_years.unique())
    s = snap.spots[uid]
    lnf = np.log(forward(s, snap.div_pts[uid], snap.profile[uid], ois, Ts, snap.date) / s)
    g = vs.assign(T=vs.tenor_years, k=np.log(vs.moneyness) - vs.tenor_years.map(dict(zip(Ts, lnf))), iv=vs.implied_vol)[["T", "k", "iv"]]
    t0 = time.perf_counter()
    p = fit_svi_jw(g)
    t_fit = time.perf_counter() - t0
    W = np.array([svi_w(p, GKM[j], t) for j, t in enumerate(GT)])
    bad = not grid_ok(W)
    dv = 0.0
    if bad:
        W2 = W
        for _ in range(3):                                   # one pass leaves a few grids a hair over the tolerance (the price-to-vol inversion); a second clears them
            W2 = lp_repair(W2)[0]
            if grid_ok(W2):
                break
        dv = float(np.abs(np.sqrt(W2 / GT[:, None]) - np.sqrt(W / GT[:, None])).max())      # largest vol change of the repair, vol units
        W = W2
    cal, conv = quote_arb(g)
    return dict(W=W, fit=p, rmse_bp=p["rmse_bp"], q_cal=bool(cal), q_conv=bool(conv), g_ok=bool(p["g_min"] >= 0), cal_ok=bool(p["calendar_ok"]),
                repaired=bool(bad), repair_dv=dv, t_fit=t_fit, atm=float(np.sqrt(svi_w(p, 0.0, GT[0]) / GT[0])), grid_ok=bool(grid_ok(W)))


def grids_for_day(snap: Snapshot, vs: pd.DataFrame) -> dict:
    """{index id: repaired grid} for every index with quotes in vs (one day's vol_surface rows)."""
    from .market import build_market
    m = build_market(snap)
    return {u: day_grid(snap, u, g, m.ois(INDEX_CCY[u]))["W"] for u, g in vs.groupby("underlying_id") if u in snap.spots}
