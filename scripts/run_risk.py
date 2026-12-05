"""Revalue the book in every scenario of an as-of day and store the P&L matrix (data/derived pnl and base). Entry point only: the engine is risk.reval. The risk page is scripts/build_risk.py.

    uv run python scripts/run_risk.py                   # as-of 2025-12-01, horizons from scenarios.shock.HORIZONS
    uv run python scripts/run_risk.py 2025-12-01 --horizon 1 --limit 12    # a trial on 12 scenarios (not stored)
    uv run python scripts/run_risk.py --plain-hs        # also the plain (unfiltered) historical set for the barrier: prints its cost first (R3)
    uv run python scripts/run_risk.py --sens            # sensitivities by bump (part 7), stored in data/derived/sens
    uv run python scripts/run_risk.py --measures        # ES, VaR, contributions, Taylor and add-on columns from the stored pnl and sens: prints, computes nothing heavy
"""
import argparse
import time

import numpy as np

from randr.book import load_book
from randr.market.snapshot import load_snapshot
from randr.pricing.ctx import PricingContext
from randr.canonical import derived
from randr.risk import addon, contrib, measures, reval, sensitivities, taylor
from randr.scenarios.shock import HORIZONS, Scenarios

import pandas as pd

SEC_PER_BARRIER = 3.7          # refit + calibrate + price (part 4's measurement), per scenario per core


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("as_of", nargs="?", default="2025-12-01")
    ap.add_argument("--horizon", type=int, action="append")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--paths", type=int)
    ap.add_argument("--plain-hs", action="store_true")
    ap.add_argument("--sens", action="store_true")
    ap.add_argument("--measures", action="store_true")
    a = ap.parse_args()
    book, snap = load_book(), load_snapshot(a.as_of)
    if a.sens:
        return run_sens(book, snap, a.as_of)
    if a.measures:
        return report(book, snap, a.as_of)
    ctx = PricingContext(**({"paths": a.paths} if a.paths else {}))
    for h in a.horizon or HORIZONS:
        t0 = time.perf_counter()
        sc = Scenarios(snap, h)
        print(f"horizon {h}: {len(sc)} scenarios built in {time.perf_counter() - t0:.0f} s", flush=True)
        n = a.limit or len(sc)
        if a.limit:
            sc = _head(sc, n)
        t0 = time.perf_counter()
        pnl, base = reval.pnl_matrix(book, snap, sc, ctx, progress=lambda k, n, s: print(f"  {k}/{n} {s:.0f} s", flush=True))
        print(f"  revalued in {time.perf_counter() - t0:.0f} s; zero-sum check: base NAV {base.sum():,.0f}", flush=True)
        if not a.limit:
            reval.write(pnl, base, sc.weights, sc.stress, a.as_of, h)
        if a.plain_hs:
            cost = len(sc) * SEC_PER_BARRIER / 12 / 60
            print(f"  plain HS barrier set: {len(sc)} SLV calibrations, about {cost:.0f} minutes on 12 cores", flush=True)
            bp = book.of_type("BARRIER")[0].id
            pp, bb = reval.pnl_matrix(book, snap, sc, ctx, plain=True, only=(bp,))
            if not a.limit:
                np.save(f"data/_cache/plain_hs_barrier_h{h}_{derived.code_key('pnl')}.npy", pp[bp].to_numpy())      # the code key in the name: a result of other code is a different file


def run_sens(book, snap, as_of):
    t0 = time.perf_counter()
    sc = Scenarios(snap, 1)
    ctx = PricingContext()
    prog = lambda k, n: print(f"  {k}/{n} {time.perf_counter() - t0:.0f} s", flush=True)
    fs = [f for f, m in zip(sc.factors, np.abs(np.nan_to_num(sc.moves)).max(axis=0)) if m > 0 and sensitivities.affected(book, f)]
    print(f"{len(fs)} factors with moves; Taylor table at the default bumps", flush=True)
    fac = sensitivities.factor_sens(book, snap, fs, sc.vol, ctx, progress=prog)
    par = [f for f in fs if f.startswith("par|")]
    print("DV01 at 0.01 bp", flush=True)
    dv = sensitivities.factor_sens(book, snap, par, sc.vol, ctx, groups=sensitivities.curve_groups(snap), size={"par": 0.01}, progress=prog)
    print("node vegas", flush=True)
    nv = sensitivities.node_vega(book, snap, ctx, progress=prog)
    print("basket correlation", flush=True)
    cs = sensitivities.corr_sens(book, snap, ctx)
    cr = pd.DataFrame(dict(name="corr|basket", position=cs.index, delta=cs.to_numpy(), gamma=float("nan"), kind="corr"))
    rows = [cr, fac.reset_index().assign(kind="factor"), dv.reset_index().assign(kind="dv01"),
            nv.assign(name=nv.uid + "|" + nv.tenor.astype(str) + "|" + nv.node.astype(str), delta=nv.vega, gamma=float("nan"), kind="node")[["name", "position", "delta", "gamma", "kind"]]]
    df = pd.concat(rows, ignore_index=True)
    df.insert(0, "date", pd.Timestamp(as_of).normalize())
    derived.write("sens", df)
    print(f"stored {len(df)} rows of sens in {time.perf_counter() - t0:.0f} s")


def _sens(as_of):
    df = derived.read("sens")
    nv = df[df.kind == "node"].copy()
    nv[["uid", "tenor", "node"]] = nv.name.str.rsplit("|", n=2, expand=True)
    nv["tenor"], nv["node"], nv["vega"] = nv.tenor.astype(int), nv.node.astype(int), nv.delta
    return df[df.kind == "factor"].set_index(["name", "position"]), df[df.kind == "dv01"].set_index(["name", "position"]), nv


def report(book, snap, as_of):
    fac, dv, nv = _sens(as_of)
    W = snap.vols
    g = addon.node_g(nv, W)
    print("\nvega buckets, SEK per vol point (tenor x band):\n", sensitivities.buckets(nv).round(0).to_string())
    for h in HORIZONS:
        pnl, base, w, stress = reval.read(as_of, h)
        tot = pnl.sum(axis=1).to_numpy()
        hl = measures.headline(tot, w)
        se = measures.bootstrap_rel_se(tot, w)
        c = contrib.grouped(contrib.euler(pnl, w), book)
        sc = Scenarios(snap, h)
        res = {u: pc.resid for u, pc in sc.vol.items()}
        ao = addon.addon(g, res, sc.days, h, w, ends=sc.ends)
        tf = taylor.taylor_pnl(fac, sc.moves, sc.factors, pnl.columns)
        tp = taylor.taylor_pnl(fac, sc.plain_moves(), sc.factors, pnl.columns)
        print(f"\n== horizon {h} ==")
        print(f"FHS full revaluation: ES97.5 {hl['es975']:,.0f}  VaR99 {hl['var99']:,.0f}  ES99 {hl['es99']:,.0f}  ES97.5/ES99 {hl['ratio']:.3f}   add-on (97.5) {ao:,.0f}")
        print("bootstrap std/mean:", {k: round(v, 4) for k, v in se.items()})
        for nm, m in (("Taylor FHS", tf), ("Taylor plain HS", tp)):
            v99, e99 = measures.var_es(m.sum(axis=1).to_numpy(), w, 0.01)
            print(f"{nm}: ES97.5 {measures.var_es(m.sum(axis=1).to_numpy(), w, 0.025)[1]:,.0f}  VaR99 {v99:,.0f}  ES99 {e99:,.0f}")
        c = c.assign(share=c.contrib / c.contrib.sum())
        print("Euler contributions to ES97.5 (SEK):\n", c.sort_values("contrib").round(3).to_string())
        print("by type:", contrib.by(c, "type").round(0).to_dict(), "\nby ccy:", contrib.by(c, "ccy").round(0).to_dict())


class _Head:
    def __init__(self, sc, n):
        self.sc, self.n, self.weights, self.stress = sc, n, sc.weights[:n], sc.stress[:n]

    def __len__(self):
        return self.n

    def snapshot(self, i, plain=False):
        return self.sc.snapshot(i, plain=plain)


def _head(sc, n):
    return _Head(sc, n)


if __name__ == "__main__":
    main()
