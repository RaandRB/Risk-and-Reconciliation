"""The Market: curves, bond z-spreads, forwards and surfaces of one Snapshot, built by one pure function (decision A2)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from randr.curves.bonds import bond_cashflows, dirty, zspread
from randr.curves.fit import Fit, fit_ois, fit_proj
from randr.forwards.equity import forward as eq_forward
from randr.forwards.fx import fx_forward
from randr.surfaces.surface import Surface

from .snapshot import INDEX_CCY, OIS, PROJ, Snapshot


@dataclass
class Market:
    snap: Snapshot
    fits: dict                  # curve_id -> Fit (5 swap curves)
    z: dict                     # bond id -> constant Z-spread over its currency's OIS curve
    surfaces: dict = field(default_factory=dict)       # index id -> Surface (empty when the snapshot has no vols)

    @property
    def date(self):
        return self.snap.date

    def curve(self, curve_id: str):
        return self.fits[curve_id].curve

    def ois(self, ccy: str):
        return self.fits[OIS[ccy]].curve

    def index_fwd(self, uid: str, T):
        s = self.snap
        return eq_forward(s.spots[uid], s.div_pts[uid], s.profile[uid], self.ois(INDEX_CCY[uid]), T, s.date)

    def fx_fwd(self, pair: str, T):
        """pair 'FX.EURSEK': SEK per EUR. Domestic is the quote currency."""
        base, quote = pair[3:6], pair[6:9]
        return fx_forward(self.snap.fx[pair], self.ois(quote), self.ois(base), T)

    def bond_dirty(self, bond_id: str) -> float:
        b = next(b for b in self.snap.bonds if b.id == bond_id)
        return dirty(bond_cashflows(b.terms, self.date.date()), self.ois(b.terms.ccy), self.z[bond_id])

    def par_error(self) -> float:
        """Largest |model par - quote| over every curve and pillar, decimal."""
        return float(max(np.abs(f.resid).max() for f in self.fits.values()))


def build_market(snap: Snapshot, interp: str = "mc") -> Market:
    """Fit the OIS curve of each currency, the IBOR curves on top, the bond Z-spreads, and a Surface per index grid in the snapshot."""
    d = snap.date.date()
    fits = {}
    for ccy, cid in OIS.items():
        ten, v = snap.par[cid]
        fits[cid] = fit_ois(list(ten), v, cid, d, interp)
    for cid, ccy in PROJ.items():
        ten, v = snap.par[cid]
        fits[cid] = fit_proj(list(ten), v, cid, fits[OIS[ccy]].curve, d, interp)
    z = {b.id: zspread(bond_cashflows(b.terms, d), fits[OIS[b.terms.ccy]].curve, b.dirty) for b in snap.bonds}
    m = Market(snap, fits, z)
    for u, W in snap.vols.items():
        m.surfaces[u] = Surface.from_grid(W, lambda T, u=u: m.index_fwd(u, T))
    return m
