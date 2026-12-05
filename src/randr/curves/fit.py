"""Curve fit by one global Newton solve on all pillars (C2), on real conventions (A5, A7).

fit_ois: an OIS curve from its own par quotes (discounting and projection on one curve; USD has only this, C1).
fit_proj: an IBOR projection curve from IBOR swap quotes, discounted on a given OIS curve.
Unknowns are the zeros at the pillars (the last accrual end of each quote); the residual is model par minus quote.
The Jacobian J = d(par)/d(zero) at the solution is kept: with it, the sensitivity of any value V to the par quotes is
dV/dq = dV/dz J^{-1} (par_sens), without refitting. No turn of year (C4).
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np

from randr.conventions.instruments import SWAPS, SwapLegs, swap_legs

from .curve import Curve


@dataclass
class Fit:
    curve: Curve
    legs: list[SwapLegs]
    quotes: np.ndarray
    jac: np.ndarray          # d(par_i) / d(z_j) at the solution
    resid: np.ndarray        # model par minus quote, decimal
    iters: int

    def par_sens(self, dv_dz: np.ndarray) -> np.ndarray:
        """Sensitivity of a value to each par quote, from its sensitivity to the pillar zeros: dV/dq = dV/dz J^-1."""
        return np.linalg.solve(self.jac.T, np.asarray(dv_dz, float))


class _Pack:
    """All quotes' cash flow times in flat arrays, so one curve evaluation prices every quote."""

    def __init__(self, legs: list[SwapLegs]):
        self.n = len(legs)
        cat = lambda f: np.concatenate([getattr(l, f) for l in legs])
        self.a, self.tp, self.ts, self.te, self.fp = cat("a"), cat("tp"), cat("ts"), cat("te"), cat("fp")
        self.fix_id = np.repeat(np.arange(self.n), [len(l.a) for l in legs])
        self.flt_id = np.repeat(np.arange(self.n), [len(l.ts) for l in legs])

    def par(self, disc: Curve, proj: Curve) -> np.ndarray:
        flt = (proj.df(self.ts) / proj.df(self.te) - 1) * disc.df(self.fp)
        ann = self.a * disc.df(self.tp)
        return np.bincount(self.flt_id, flt, self.n) / np.bincount(self.fix_id, ann, self.n)


def _newton(price, z0, q, tol=1e-16, max_iter=30):
    """Solve price(z) = q to machine precision. Returns z, J = d price / d z at z, residual, iterations.

    Monotone convex is smooth in the zeros but strongly curved where forwards are nearly flat (its shape depends on
    ratios of the small node-forward gaps): a two-point difference with step 1e-6 is off by about 1e-3 there. Newton
    steps use two points at 1e-7; the Jacobian returned for par sensitivities uses the five-point stencil (error h^4).
    """
    def jac(z, h=1e-7, five=False):
        J = np.empty((len(q), len(z)))
        for j in range(len(z)):
            e = np.zeros(len(z)); e[j] = h
            if five:
                J[:, j] = (8 * (price(z + e) - price(z - e)) - (price(z + 2 * e) - price(z - 2 * e))) / (12 * h)
            else:
                J[:, j] = (price(z + e) - price(z - e)) / (2 * h)
        return J

    z = z0.copy()
    r = price(z) - q
    it = 0
    while it < max_iter:
        it += 1
        J = jac(z)
        step = np.linalg.solve(J, r)
        z = z - step
        r = price(z) - q
        if np.abs(r).max() < tol or np.abs(step).max() < 1e-15:
            break
    return z, jac(z, five=True), r, it


def _legs(date, tenors, curve_id):
    conv = SWAPS[curve_id]
    legs = [swap_legs(date, t, conv) for t in tenors]
    order = np.argsort([l.pillar for l in legs])
    return [legs[i] for i in order], order


def fit_ois(tenors, quotes, curve_id: str, date: dt.date, interp: str = "mc") -> Fit:
    """OIS curve for curve_id (e.g. "EUR.OIS.ESTR") on date from par quotes (decimal) at tenors ("1W", "18M", "10Y")."""
    legs, order = _legs(date, tenors, curve_id)
    q = np.asarray(quotes, float)[order]
    t = np.array([l.pillar for l in legs])
    pack = _Pack(legs)

    def price(z):
        c = Curve(t, z, interp)
        return pack.par(c, c)

    z, J, r, it = _newton(price, q.copy(), q)
    return Fit(Curve(t, z, interp), legs, q, J, r, it)


def fit_proj(tenors, quotes, curve_id: str, disc: Curve, date: dt.date, interp: str = "mc") -> Fit:
    """IBOR projection curve for curve_id (e.g. "EUR.IRS.EURIBOR6M"), discounted on the OIS curve disc."""
    legs, order = _legs(date, tenors, curve_id)
    q = np.asarray(quotes, float)[order]
    t = np.array([l.pillar for l in legs])
    pack = _Pack(legs)
    z, J, r, it = _newton(lambda z: pack.par(disc, Curve(t, z, interp)), q.copy(), q)
    return Fit(Curve(t, z, interp), legs, q, J, r, it)
