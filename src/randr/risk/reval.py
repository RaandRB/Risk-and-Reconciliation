"""The revaluation engine (decisions A4, R7, P2, R3; SPEC §B9).

pnl_matrix revalues the book in every scenario: shock the day's snapshot, rebuild the market, price every position (pricing.book.value). Shocks are
instantaneous (R7): the path state of the as-of day (barrier knocked or not, realised variance, cash) is held fixed. Every scenario prices with the same
PricingContext, so a position's Monte Carlo draws are the same in every scenario and in the base (common random numbers, P2): the scenario P&L is the
difference of two prices on the same paths, not of two noisy prices. The matrix is scenario x position in SEK, written with the base values to the derived
store (tables pnl and base, one set per horizon).

Scenarios are anything with len(), .snapshot(i) and .weights (scenarios.shock.Scenarios, or a stub in tests). The pool is fork-based, so the
scenario set (30 s to build) and the book are inherited, not pickled.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from randr.book import Book, State, to_sek
from randr.book import state as book_state
from randr.canonical import derived
from randr.market.market import build_market
from randr.pricing import book as pricing_book
from randr.pricing import slv
from randr.pricing.bergomi import load_bergomi
from randr.pricing.ctx import PricingContext
from randr.pricing.instruments import T_of, df1

_JOB: dict = {}


def _price(book, snap, st, ctx, pricer):
    return pricer(book, build_market(snap), st, ctx).set_index("id").sek


def _one(i):
    j = _JOB
    return i, _price(j["book"], j["scen"].snapshot(i, **j["kw"]), j["st"], j["ctx"], j["pricer"]).to_numpy()


def pnl_matrix(book: Book, snap, scen, ctx: PricingContext | None = None, st: State | None = None, pricer=pricing_book.value,
               workers: int | None = None, plain: bool = False, only: tuple = (), progress=None):
    """(pnl, base): pnl is a DataFrame scenario x position (SEK, value in the scenario minus the base value), base a Series of SEK values by position.
    only: restrict to these position ids (the plain-HS barrier set prices the barrier alone). plain: the unfiltered moves."""
    ctx = ctx or PricingContext()
    if only:
        book = replace(book, positions=tuple(p for p in book.positions if p.id in only))
    st = st or book_state(book, snap.date)
    base = _price(book, snap, st, ctx, pricer)
    n = len(scen)
    _JOB.update(book=book, scen=scen, st=st, ctx=ctx, pricer=pricer, kw={"plain": True} if plain else {})
    out = np.zeros((n, len(base)))
    w = workers if workers is not None else min(os.cpu_count() or 1, n)
    t0 = time.perf_counter()
    if w <= 1:
        res = map(_one, range(n))
    else:
        pool = mp.get_context("fork").Pool(w)
        res = pool.imap_unordered(_one, range(n), chunksize=1)
    for k, (i, v) in enumerate(res):
        out[i] = v
        if progress and (k + 1) % 50 == 0:
            progress(k + 1, n, time.perf_counter() - t0)
    if w > 1:
        pool.close()
        pool.join()
    return pd.DataFrame(out - base.to_numpy(), columns=base.index), base


# ---------------------------------------------------------------- the derived tables
TABLES = ("pnl", "base")


def write(pnl: pd.DataFrame, base: pd.Series, weights, stress, as_of, horizon: int, root=derived.ROOT) -> None:
    """Replace the (as_of, horizon) rows of pnl and base: the tables hold every as-of day and horizon run so far."""
    d = pd.Timestamp(as_of).normalize()
    p = pnl.copy()
    p.insert(0, "scenario", np.arange(len(p)))
    p.insert(0, "horizon", horizon)
    p.insert(0, "date", d)
    p["weight"], p["stress"] = np.asarray(weights, float), np.asarray(stress, bool)
    b = pd.DataFrame(dict(date=d, horizon=horizon, position=base.index, value=base.to_numpy()))
    for name, new in (("pnl", p), ("base", b)):
        if derived.current(name, root):
            old = derived.read(name, root=root)
            old = old[~((old.date == d) & (old.horizon == horizon))]
            new = pd.concat([old, new], ignore_index=True)
        derived.write(name, new, root=root)


def read(as_of, horizon: int = 1, root=derived.ROOT):
    """(pnl, base, weights, stress) of one as-of day and horizon: pnl scenario x position."""
    d = pd.Timestamp(as_of).normalize()
    p, b = derived.read("pnl", d, d, root=root), derived.read("base", d, d, root=root)
    p, b = p[p.horizon == horizon].sort_values("scenario"), b[b.horizon == horizon]
    pos = [c for c in p.columns if c not in ("date", "horizon", "scenario", "weight", "stress")]
    return p[pos].reset_index(drop=True), b.set_index("position").value, p.weight.to_numpy(), p.stress.to_numpy(bool)


# ---------------------------------------------------------------- the barrier's noise (P2)
def _barrier_prices(terms, market, st, ctx, seeds):
    """The SLV barrier on one market at each seed: (value per unit, knocked flags) from calibrate + simulate. Same normals for the same seed."""
    u, T, n, lnF = slv._setup(terms, market, ctx)
    b = ctx.bergomi or load_bergomi(u, market.date)
    rho, xi, kappa = slv.heston_part(b, ctx.eta)
    df = df1(market.ois(terms["ccy"]), T)
    out = []
    for s in seeds:
        lev = slv.calibrate(market.surfaces[u], lnF, T, rho, xi, kappa, ctx.eta, ctx.paths, ctx.bins, s)
        x, ko, _ = slv.simulate(lev, lnF, rho, xi, kappa, ctx.eta, ctx.paths, s, np.log(terms["barrier"]))
        out.append((df * np.where(ko, np.maximum(terms["strike"] - np.exp(x), 0.0), 0.0).mean(), ko))
    return out


def _noise_one(i):
    j = _JOB
    p, ctx = j["pos"], j["ctx"]
    terms = dict(j["pos"].terms, id=p.id, ccy=p.ccy)
    mk = build_market(j["scen"].snapshot(i))
    seeds = (ctx.seed, ctx.seed + 1000)
    r = _barrier_prices(terms, mk, j["st"], ctx, seeds)
    return i, [v for v, _ in r], [ko for _, ko in r]


def barrier_noise(book: Book, snap, scen, idx, ctx: PricingContext, workers: int | None = None) -> pd.DataFrame:
    """For the scenarios idx: the barrier's P&L (SEK) at two independent seeds, and the knock-in flip rate (the share of paths whose knock-in flag
    differs from the base's on the same normals). The scenario P&L's standard error is the two P&Ls' spread over sqrt 2."""
    p = book.of_type("BARRIER")[0]
    st = book_state(book, snap.date)
    q, fx = p.qty(snap.date) * p.terms["quantity"], to_sek(snap.fx, p.ccy)
    terms = dict(p.terms, id=p.id, ccy=p.ccy)
    seeds = (ctx.seed, ctx.seed + 1000)
    b0 = _barrier_prices(terms, build_market(snap), st, ctx, seeds)
    _JOB.update(pos=p, scen=scen, st=st, ctx=ctx)
    idx = list(idx)
    w = workers if workers is not None else min(os.cpu_count() or 1, len(idx))
    if w <= 1:
        res = list(map(_noise_one, idx))
    else:
        with mp.get_context("fork").Pool(w) as pool:
            res = pool.map(_noise_one, idx, chunksize=1)
    rows = []
    for i, v, ko in res:
        rows.append(dict(scenario=i, pnl_a=q * fx * (v[0] - b0[0][0]), pnl_b=q * fx * (v[1] - b0[1][0]),
                         flip=float(np.mean(ko[0] != b0[0][1])), knocked=float(ko[0].mean())))
    return pd.DataFrame(rows).set_index("scenario")
