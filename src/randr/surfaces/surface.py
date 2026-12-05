"""The surface the pricers read, rebuilt from a (repaired) grid (decision P1).

Surface.from_grid refits SVI-JW on each of the 5 tenor rows of the 5 x 25 grid of ln w (S2). The surface is therefore smooth in k
(strike derivatives of every slice exist, which Dupire needs) and the same construction applies to today's grid and every scenario grid.

Two things the build had to name (P1):
* The join in T. Slices are read at fixed k: each is lifted to the running maximum of the earlier ones, then total variance is linear
  in T between expiries, proportional to T before the first and the last forward variance carried on after the last (surfaces.svi.join_T).
  So d w / dT is piecewise constant and jumps at the three interior expiries; it is never negative, so local variance is never
  negative, but it can be zero (the running maximum flattens a crossed pair) and Dupire (part 4) floors it.
* A refit that fails (P5). A slice whose SVI-JW fit has Durrleman's g below zero somewhere on the grid's k range is replaced by an
  eSSVI fit of its grid row (surfaces.essvi.fit_essvi_slice): theta, rho and phi inside the butterfly bounds, so g >= 0 at every k, and
  smooth in k, which Dupire needs. It refits worse than SVI-JW (three parameters); surface.kinds says which slices are "essvi" and
  n_fallback counts them. (Before P5 the replacement was the grid row, linear in total variance between nodes: kinked, and Dupire's
  local vol spiked at the nodes.) A refit pair that crosses is not a fallback: the running maximum above lifts it. n_cross counts those.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .essvi import essvi_slice_w, fit_essvi_slice
from .grid import GKM, GT
from .svi import fit_svi_jw, join_T, svi_g, svi_slice

G_TOL = 1e-8             # a slice fails Durrleman if g falls below minus this on the grid's k range


class Surface:
    def __init__(self, W: np.ndarray, fit: dict, kinds: list[str], fwd=None, essvi: dict | None = None):
        self.W, self.fit, self.kinds, self.fwd = W, fit, kinds, fwd
        self.essvi = essvi or {}                          # slice index -> (theta, rho, phi) of the eSSVI replacements
        self.Ts = GT
        self.n_fallback = sum(kd == "essvi" for kd in kinds)
        self.n_cross = int(fit["n_cross"])

    @classmethod
    def from_grid(cls, W: np.ndarray, fwd=None) -> "Surface":
        """W: total variance on the standard grid (5 tenors x 25 nodes, nodes at surfaces.grid.GKM). fwd: T -> forward, for strikes."""
        W = np.asarray(W, float)
        g = pd.DataFrame(dict(T=np.repeat(GT, GKM.shape[1]), k=GKM.ravel(), iv=np.sqrt(W / GT[:, None]).ravel()))
        fit = fit_svi_jw(g)
        kinds, es = [], {}
        for j in range(len(GT)):
            gmin = float(svi_g(np.linspace(*fit["kq"][j], 201), *fit["raw"][j]).min())
            if gmin >= -G_TOL:
                kinds.append("svi")
            else:
                kinds.append("essvi")
                es[j] = fit_essvi_slice(GKM[j], W[j])
        return cls(W, fit, kinds, fwd, es)

    def _slice(self, j: int, k):
        if self.kinds[j] == "svi":
            return svi_slice(self.fit, j, k)
        return essvi_slice_w(k, *self.essvi[j])

    def w(self, k, T):
        """Total variance at log-moneyness k = ln(K/F(T)) and expiry T."""
        return join_T(self.Ts, self._slice, k, T)

    def iv(self, K, T):
        """Implied vol at strike K and expiry T (needs fwd)."""
        T = np.asarray(T, float)
        k = np.log(np.asarray(K, float) / self.fwd(T))
        return np.sqrt(self.w(k, T) / T)

    def slice(self, T: float):
        """The smile at expiry T as a function of k."""
        return lambda k: self.w(k, T)

    def refit_error(self) -> np.ndarray:
        """Surface minus the grid it was built from, in vol (decimal), per node (5 x 25)."""
        w = np.array([self.w(GKM[j], GT[j]) for j in range(len(GT))])
        return np.sqrt(np.maximum(w, 0) / GT[:, None]) - np.sqrt(self.W / GT[:, None])

    def t_jumps(self, k=None) -> np.ndarray:
        """Jump of d w / dT at each interior expiry, relative to the mean slope either side, at the given k (default the ATM node)."""
        k = np.array([0.0]) if k is None else np.atleast_1d(np.asarray(k, float))
        h = 1e-6
        out = []
        for T in GT[1:-1]:
            left = (self.w(k, T) - self.w(k, T - h)) / h
            right = (self.w(k, T + h) - self.w(k, T)) / h
            out.append(np.abs(right - left) / np.maximum((left + right) / 2, 1e-12))
        return np.array(out)
