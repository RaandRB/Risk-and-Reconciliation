"""Sensitivities (decisions R8, R11, M2): bump quotes in a Snapshot, rebuild the market, revalue. The same path as a scenario: shock(snap, moves) -> build_market ->
pricing.value, central differences, the same PricingContext (common random numbers) on both sides.

Bump size matters: monotone convex has limiter kinks, so a 1 bp bump of one par quote is not linear (the 2028 bond's 2Y key rate is 11% off at 1 bp and the key rates then miss the parallel
DV01 by 11%); at 0.01 bp they sum to it within 3e-7. DV01s use size={"par": 0.01}; the Taylor table keeps 1 bp, the secant over the moves it multiplies.

Two sets. factor_sens bumps each scenario factor alone (a par quote in bp, a spot, FX or dividend point in log, a Z-spread in bp, a vol PCA score): delta and diagonal
gamma by position in the factor's own unit, which is what the Taylor VaR multiplies the scenario moves by. A key-rate DV01 is the delta of a par quote; the parallel
DV01 of a curve bumps all its quotes together. node_vega bumps one node of an index's 5 x 25 vol grid by half a vol point each way: SEK per vol point by position,
summed over nodes into the tenor x moneyness-band buckets (R11) and, scaled to ln w, the node vegas the residual add-on needs. Vol-of-vol is held fixed (M2).
"""
from __future__ import annotations

import multiprocessing as mp
import os
from dataclasses import replace

import numpy as np
import pandas as pd

from randr.book import Book, State
from randr.book import state as book_state
from randr.market.market import build_market
from randr.pricing import book as pricing_book
from randr.pricing.ctx import PricingContext
from randr.scenarios.factors import kind
from randr.scenarios.shock import shock
from randr.surfaces.grid import GKM, GT

SIZE = {"par": 1.0, "z": 1.0, "spot": 0.01, "fx": 0.01, "div": 0.01, "vol": 0.1}      # bump of each factor kind, in the factor's unit
VEGA_H = 0.005                                                                       # half a vol point each way on a node
BANDS = {"wing-": range(0, 4), "put": range(4, 10), "atm": range(10, 15), "call": range(15, 21), "wing+": range(21, 25)}   # nodes of the 25-node row (R11)
_JOB: dict = {}


def underlyings(p) -> set:
    t = p.terms
    return set(t.get("underlying_ids", ())) | ({t["underlying_id"]} if "underlying_id" in t else set())


def affected(book: Book, factor: str | None) -> tuple:
    """The positions a bump of this factor can move: index factors reach the positions on that index (and the basket); a Z-spread its bond; the rest all."""
    k, name = (kind(factor), factor.split("|")[1]) if factor else ("all", "")
    if k in ("spot", "div", "vol"):
        return tuple(p for p in book.positions if name in underlyings(p))
    if k == "z":
        return tuple(p for p in book.positions if p.id == name)
    return book.positions


def _sek(book, positions, snap, st, ctx, pricer):
    b = replace(book, positions=positions)
    return pricer(b, build_market(snap), st, ctx).set_index("id").sek


def _bump(job_i):
    j = _JOB
    moves, h, positions, node = j["tasks"][job_i]
    if node is None:
        up, dn = (shock(j["snap"], {f: s * h for f, s in moves.items()}, j["vol"], j["mkt"]),
                  shock(j["snap"], {f: -s * h for f, s in moves.items()}, j["vol"], j["mkt"]))
    else:
        u, jj, ii = node
        W = j["snap"].vols[u]
        sig = np.sqrt(W[jj, ii] / GT[jj])
        mk = lambda s: replace(j["snap"], vols={**j["snap"].vols, u: _set(W, jj, ii, (sig + s * h) ** 2 * GT[jj])})
        up, dn = mk(1), mk(-1)
    return job_i, _sek(j["book"], positions, up, j["st"], j["ctx"], j["pricer"]), _sek(j["book"], positions, dn, j["st"], j["ctx"], j["pricer"])


def _set(W, j, i, v):
    W = W.copy()
    W[j, i] = v
    return W


def _run(book, snap, tasks, st, ctx, pricer, vol, workers, progress=None):
    ctx = ctx or PricingContext()
    st = st or book_state(book, snap.date)
    pos = tuple(p for p in book.positions)
    _JOB.update(book=book, snap=snap, tasks=tasks, st=st, ctx=ctx, pricer=pricer, vol=vol, mkt=build_market(snap))
    v0 = _sek(book, pos, snap, st, ctx, pricer)
    n = len(tasks)
    w = workers if workers is not None else min(os.cpu_count() or 1, n)
    if w <= 1:
        res = map(_bump, range(n))
    else:
        pool = mp.get_context("fork").Pool(w)
        res = pool.imap_unordered(_bump, range(n), chunksize=1)
    out = [None] * n
    for k, r in enumerate(res):
        out[r[0]] = r[1:]
        if progress and (k + 1) % 20 == 0:
            progress(k + 1, n)
    if w > 1:
        pool.close()
        pool.join()
    return v0, out


def factor_sens(book: Book, snap, factors, vol: dict | None = None, ctx: PricingContext | None = None, st: State | None = None,
                pricer=pricing_book.value, workers: int | None = None, groups: dict | None = None, progress=None,
                size: dict | None = None) -> pd.DataFrame:
    """Delta and gamma of every position to each factor (central, in the factor's unit). groups: {name: {factor: size}} are extra bumps of several
    factors at once (the parallel DV01 of a curve). Returns a frame indexed by (name, position) with delta (SEK per unit) and gamma (SEK per unit squared)."""
    sz = {**SIZE, **(size or {})}
    tasks, names = [], []
    for f in factors:
        tasks.append(({f: 1.0}, sz[kind(f)], affected(book, f), None))
        names.append(f)
    for g, mv in (groups or {}).items():
        tasks.append((mv, sz[kind(next(iter(mv)))], book.positions, None))
        names.append(g)
    v0, res = _run(book, snap, tasks, st, ctx, pricer, vol, workers, progress)
    rows = []
    for nm, (mv, h, pos, _), (vp, vm) in zip(names, tasks, res):
        d = (vp - vm) / (2 * h)
        g = (vp - 2 * v0[vp.index] + vm) / h ** 2
        rows += [dict(name=nm, position=i, delta=d[i], gamma=g[i]) for i in vp.index]
    return pd.DataFrame(rows).set_index(["name", "position"])


def corr_sens(book: Book, snap, ctx: PricingContext | None = None, st: State | None = None, pricer=pricing_book.value, h: float = 0.01) -> pd.Series:
    """SEK per unit of correlation by position: every off-diagonal basket correlation bumped by +-h together (PricingContext.corr_bump), central, common
    random numbers. Only the positions that read a correlation (baskets) are revalued; the rest are zero."""
    ctx = ctx or PricingContext()
    st = st or book_state(book, snap.date)
    pos = tuple(p for p in book.positions if p.type == "BASKET")
    mk = build_market(snap)
    sub = replace(book, positions=pos)
    vp, vm = (pricer(sub, mk, st, replace(ctx, corr_bump=sg * h)).set_index("id").sek for sg in (1, -1))
    return ((vp - vm) / (2 * h)).rename("corr")


def node_vega(book: Book, snap, ctx: PricingContext | None = None, st: State | None = None, pricer=pricing_book.value,
              workers: int | None = None, uids=None, nodes=None, progress=None) -> pd.DataFrame:
    """SEK per vol point of each position to each node of each index's grid: rows (uid, tenor index, node index, position). nodes: restrict to a list of (tenor, node)."""
    tasks, keys = [], []
    for u in (uids or snap.vols):
        pos = tuple(p for p in book.positions if u in underlyings(p))
        for j in range(GT.size):
            for i in range(GKM.shape[1]):
                if nodes is None or (j, i) in nodes:
                    tasks.append(({}, VEGA_H, pos, (u, j, i)))
                    keys.append((u, j, i))
    _, res = _run(book, snap, tasks, st, ctx, pricer, None, workers, progress)
    rows = []
    for (u, j, i), (vp, vm) in zip(keys, res):
        v = (vp - vm) / (2 * VEGA_H) * 0.01
        rows += [dict(uid=u, tenor=j, node=i, position=p, vega=v[p]) for p in v.index]
    return pd.DataFrame(rows)


def buckets(nv: pd.DataFrame) -> pd.DataFrame:
    """Vega by grid tenor x moneyness band (R11), SEK per vol point over the whole bucket, summed over positions and indices; tenors in the rows."""
    band = {i: b for b, r in BANDS.items() for i in r}
    d = nv.assign(band=nv.node.map(band), T=nv.tenor.map(dict(enumerate(GT))))
    return d.pivot_table(index="T", columns="band", values="vega", aggfunc="sum").reindex(columns=list(BANDS)).fillna(0.0)


def curve_groups(snap) -> dict:
    """The parallel bump of each swap curve: every par quote of the curve at once."""
    return {f"par|{cid}|parallel": {f"par|{cid}|{t}": 1.0 for t in ten} for cid, (ten, _) in snap.par.items()}
