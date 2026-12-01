"""Zero-rate curve, OIS and IBOR par rates, bootstrap.

Still the generator's simplified conventions (annual fixed leg, simple below 1Y), cubic spline or log-linear DF, and
least squares. Decided but not built yet: real conventions (A5), global Newton (C2), monotone convex (C3)."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares


# ------------------------------------------------------------------ curves (generator conventions: annual fixed leg, simple < 1Y)
class Curve:
    def __init__(self, t, z, method):
        self.t, self.z, self.m = np.asarray(t, float), np.asarray(z, float), method
        if method == "spline":
            self.cs = CubicSpline(self.t, self.z, bc_type="natural")

    def zero(self, x):
        x = np.atleast_1d(np.asarray(x, float))
        if self.m == "flat":   # log-linear discount factors = piecewise flat forwards
            y = np.interp(x, np.r_[0.0, self.t], np.r_[0.0, self.z * self.t])
            return y / np.maximum(x, 1e-12)
        return np.where(x < self.t[0], self.z[0], np.where(x > self.t[-1], self.z[-1], self.cs(np.clip(x, self.t[0], self.t[-1]))))

    def df(self, x):
        x = np.atleast_1d(np.asarray(x, float))
        return np.exp(-self.zero(x) * x)

    def fwd(self, x, h=1e-4):
        x = np.asarray(x, float)
        return -(np.log(self.df(x + h)) - np.log(self.df(x - h))) / (2 * h)

    def simple_fwd(self, x, tau):
        x = np.asarray(x, float)
        return (self.df(x) / self.df(x + tau) - 1) / tau


def pay_times(t):
    pay = np.arange(1, int(round(t)) + 1, dtype=float)
    f = t % 1
    return np.r_[f, pay[:-1] + f] if f else pay


def par_ois(c, t):
    if t < 1:
        return (1 / c.df(t)[0] - 1) / t
    p = pay_times(t)
    return (1 - c.df(p)[-1]) / (c.df(p) * np.diff(np.r_[0.0, p])).sum()


def par_ibor(proj, disc, t, tau):
    p = pay_times(t)
    fl = np.arange(tau, t + 1e-9, tau)
    L = (proj.df(fl - tau) / proj.df(fl) - 1) / tau
    return (tau * L * disc.df(fl)).sum() / (disc.df(p) * np.diff(np.r_[0.0, p])).sum()


def bootstrap(t, q, method):
    sol = least_squares(lambda z: np.array([par_ois(Curve(t, z, method), x) for x in t]) - q, q.copy(), xtol=1e-15, ftol=1e-15, gtol=1e-15)
    return Curve(t, sol.x, method), float(np.abs(sol.fun).max())


def bootstrap_proj(t, q, disc, tau, method="spline"):
    sol = least_squares(lambda z: np.array([par_ibor(Curve(t, z, method), disc, x, tau) for x in t]) - q, q.copy(), xtol=1e-15, ftol=1e-15, gtol=1e-15)
    return Curve(t, sol.x, method), float(np.abs(sol.fun).max())
