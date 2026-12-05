"""Scenarios (decisions R1, R9, C6, C8, S2): the shock applied to a Snapshot, and the set of weighted block scenarios of a day.

shock(snapshot, moves) moves quotes, never zeros or prices (C6): par quotes in bp, spots and FX in log, dividend points per year in log,
the vol grid's ln w through the PCA loadings, and each bond's Z-spread in bp. The result is a Snapshot; build_market turns it into a Market.
A bond's dirty price in the shocked snapshot is its price on the shocked curve at today's Z-spread plus the Z-spread move, so the market
rebuilt from it carries that Z-spread.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from randr.canonical import derived
from randr.curves.bonds import bond_cashflows, dirty
from randr.curves.fit import fit_ois
from randr.market.market import Market, build_market
from randr.market.snapshot import OIS, BondQuote, Snapshot

from . import fhs
from .factors import changes, kind, levels
from .vol import VolPCA, scenario_grid, vol_pca

BP = 1e-4
HORIZONS = (1, 5)                                         # R9; 10 days is an edit of this tuple


def shock(snap: Snapshot, moves, vol: dict | None = None, base: Market | None = None) -> Snapshot:
    """The snapshot after moves (a Series or dict keyed by factor name; a missing or NaN factor does not move).
    vol: {index id: VolPCA} to turn the vol|<uid>|<k> scores into a change of ln w. base: the market of snap, for the bond Z-spreads."""
    mv = {k: float(v) for k, v in dict(moves).items() if np.isfinite(v) and v != 0.0}
    if not mv:
        return snap
    par = {}
    for cid, (ten, v) in snap.par.items():
        d = np.array([mv.get(f"par|{cid}|{t}", 0.0) for t in ten]) * BP
        par[cid] = (ten, v + d) if d.any() else (ten, v)
    spots = {u: s * np.exp(mv.get(f"spot|{u}", 0.0)) for u, s in snap.spots.items()}
    div = {u: s * np.exp(pd.Series({y: mv.get(f"div|{u}|{y}", 0.0) for y in s.index})) for u, s in snap.div_pts.items()}
    fx = dict(snap.fx)
    fx["FX.EURSEK"] *= np.exp(mv.get("fx|FX.EURSEK", 0.0))
    fx["FX.USDSEK"] *= np.exp(mv.get("fx|FX.USDSEK", 0.0))
    fx["FX.EURUSD"] = fx["FX.EURSEK"] / fx["FX.USDSEK"]
    vols = dict(snap.vols)
    for u, pc in (vol or {}).items():
        if u in vols:
            sc = np.array([mv.get(f"vol|{u}|{k}", 0.0) for k in range(pc.npc)])
            if sc.any():
                vols[u] = scenario_grid(vols[u], pc.E @ sc)[0]
    out = replace(snap, par=par, spots=spots, div_pts=div, fx=fx, vols=vols)
    bonds = snap.bonds
    if any(kind(k) in ("par", "z") for k in mv):
        base = base or build_market(snap)
        d = snap.date.date()
        curves = {c: fit_ois(list(par[OIS[c]][0]), par[OIS[c]][1], OIS[c], d).curve for c in OIS}
        bonds = tuple(BondQuote(b.id, b.terms, float(dirty(bond_cashflows(b.terms, d), curves[b.terms.ccy],
                                                          base.z[b.id] + mv.get(f"z|{b.id}", 0.0) * BP))) for b in snap.bonds)
    return replace(out, bonds=bonds)


class Scenarios:
    """The weighted block scenarios of one day: weights, the set (filtered 1000 days or stress), the first day of each block, and
    snapshot(i), the day's snapshot shocked by block i. Every factor of a block takes the same days (R1)."""

    def __init__(self, snap: Snapshot, horizon: int = 1, lam: float = fhs.LAM, root="data/canonical", with_vol: bool = True):
        t = snap.date
        self.snap, self.horizon, self.base = snap, horizon, build_market(snap)
        lv = levels(None, t, root)
        self.vol = {u: vol_pca(u, t) for u in snap.vols} if with_vol else {}
        for pc in self.vol.values():
            lv = lv.join(pc.scores, how="outer")
        dx = changes(lv)
        z, sig_T, flo = fhs.filter_panel(dx, lam)
        atm = derived.read("vol_checks", None, t)
        atm = atm[atm.uid == "INDEX.SX5E"].set_index("date").atm
        starts, self.weights, self.stress = fhs.scenario_blocks(dx.index, horizon, fhs.stress_window(atm))
        self.factors = list(dx.columns)
        self.days, self.starts, self.z = dx.index[starts], starts, z
        self.ends = dx.index[starts + horizon - 1]                  # the last day of each block (the first, for one day)
        self.moves = fhs.block_shock(z.values, starts, horizon, sig_T.values, flo.values, lam)
        self.sig_T, self.floor = sig_T, flo
        self._dx = np.nan_to_num(dx.values)

    def __len__(self):
        return len(self.weights)

    def plain_moves(self) -> np.ndarray:
        """The unfiltered historical moves of every block (blocks x factors): the sum of its days' raw changes."""
        c = np.vstack([np.zeros(self._dx.shape[1]), np.cumsum(self._dx, axis=0)])
        return c[self.starts + self.horizon] - c[self.starts]

    def snapshot(self, i: int, plain: bool = False) -> Snapshot:
        """plain: the unfiltered historical moves of the same block (plain historical simulation, R3's barrier set) instead of the rescaled ones."""
        mv = self.plain_moves()[i] if plain else self.moves[i]
        return shock(self.snap, pd.Series(mv, index=self.factors), self.vol, self.base)


def scenario_snapshots(snap: Snapshot, horizon: int = 1, **kw) -> Scenarios:
    return Scenarios(snap, horizon, **kw)
