"""The daily batch (decision A4): for every equity day, the curves, bond Z-spreads, SVI-JW fits, repaired vol grids and their checks,
written to data/derived by canonical.derived. Incremental: only the days not yet stored are computed, and a table written by other
model code is recomputed whole (derived.dates is empty for it). Days run in a process pool; a day is a pure function of the data."""
from __future__ import annotations

import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from randr.canonical import derived
from randr.canonical import market as canon
from randr.surfaces.surface import Surface

from . import volgrid
from .market import build_market
from .snapshot import INDEX_CCY, ROOT, make_snapshot, read_inputs

TABLES = ("curves", "zspread", "svi_jw", "vol_grid", "vol_checks")
_G: dict = {}


def day(t: pd.Timestamp) -> dict:
    """All rows of one day, by table."""
    inp, vs = _G["inp"], _G["vs"]
    snap = make_snapshot(inp, t, _G["root"])
    m = build_market(snap)
    out = {k: [] for k in TABLES}
    for cid, f in m.fits.items():
        for p, z, q, r in zip(f.curve.t, f.curve.z, f.quotes, f.resid):
            out["curves"].append(dict(date=t, curve_id=cid, pillar=float(p), zero=float(z), quote=float(q), resid=float(r)))
    for b in snap.bonds:
        out["zspread"].append(dict(date=t, instrument_id=b.id, z=m.z[b.id], dirty=b.dirty))
    for u, g in vs.get_group(t).groupby("underlying_id") if t in vs.groups else []:
        if u not in snap.spots:
            continue
        r = volgrid.day_grid(snap, u, g, m.ois(INDEX_CCY[u]))
        p = r["fit"]
        for j, T in enumerate(p["T"]):
            v, psi, pp, c, vt = (float(x) for x in p["jw"][j])
            out["svi_jw"].append(dict(date=t, uid=u, T=float(T), v=v, psi=psi, p=pp, c=c, vt=vt, rmse_bp=p["rmse_slice"][j]))
        out["vol_grid"].append(dict(date=t, uid=u, W=r["W"].ravel().tolist(), repaired=r["repaired"]))
        s = Surface.from_grid(r["W"])
        out["vol_checks"].append(dict(date=t, uid=u, rmse_bp=r["rmse_bp"], q_cal=r["q_cal"], q_conv=r["q_conv"], g_ok=r["g_ok"], cal_ok=r["cal_ok"],
                                      repaired=r["repaired"], repair_dv=r["repair_dv"], grid_ok=r["grid_ok"], atm=r["atm"], t_fit=r["t_fit"],
                                      n_fallback=s.n_fallback, n_cross=s.n_cross, refit_err=float(np.abs(s.refit_error()).max()),
                                      t_jump=float(s.t_jumps().max())))
    return out


def _chunk(ts) -> dict:
    out = {k: [] for k in TABLES}
    for t in ts:
        for k, v in day(t).items():
            out[k] += v
    return out


def run_daily(root=ROOT, start=None, end=None, rebuild: bool = False, workers: int | None = None, chunk: int = 8, log=print) -> dict:
    """Compute and store the days not yet stored. Returns the number of days computed and the rows written, by table."""
    vs_all = canon.load(root, "vol_surface", start=start, end=end)
    days = pd.DatetimeIndex(sorted(vs_all.date.unique()))
    have = set() if rebuild else set.intersection(*(derived.dates(t) for t in TABLES))
    todo = [d for d in days if d not in have]
    if not todo:
        return dict(days=0)
    from .snapshot import _ex_div
    _ex_div(str(root))                                       # read once before the fork
    lo, hi = min(todo) - pd.Timedelta(days=15), max(todo)
    _G.update(inp=read_inputs(lo, hi, None, root), vs=vs_all[vs_all.date.isin(todo)].groupby("date"), root=root)
    parts = [todo[i:i + chunk] for i in range(0, len(todo), chunk)]
    rows = {k: [] for k in TABLES}
    t0 = time.perf_counter()
    with ProcessPoolExecutor(workers or os.cpu_count(), mp_context=mp.get_context("fork")) as ex:
        for i, out in enumerate(ex.map(_chunk, parts)):
            for k, v in out.items():
                rows[k] += v
            if i % 10 == 0:
                log(f"  {min((i + 1) * chunk, len(todo))}/{len(todo)} days, {time.perf_counter() - t0:.0f}s")
    written = {}
    for k in TABLES:
        new = pd.DataFrame(rows[k])
        old = derived.read(k) if (not rebuild and derived.current(k)) else None
        df = new if old is None else pd.concat([old, new], ignore_index=True)
        sort = ["date"] + [c for c in ("curve_id", "instrument_id", "uid", "pillar", "T") if c in df]
        written[k] = derived.write(k, df.sort_values(sort).reset_index(drop=True))
    return dict(days=len(todo), rows=written, seconds=time.perf_counter() - t0)
