"""A zero curve on the ACT/365F time axis of its valuation date, given by pillar zeros and an interpolation (C3)."""
from __future__ import annotations

import numpy as np

from .interp import INTERP


class Curve:
    """Continuously compounded zeros z at pillar times t; interp "mc" (monotone convex, the default) or "loglin"."""

    def __init__(self, t, z, interp: str = "mc"):
        self.t, self.z, self.interp = np.asarray(t, float), np.asarray(z, float), interp
        self._i = INTERP[interp](self.t, self.z)

    def df(self, x):
        return np.exp(-self._i.y(np.atleast_1d(np.asarray(x, float))))

    def zero(self, x):
        x = np.atleast_1d(np.asarray(x, float))
        return self._i.y(x) / np.maximum(x, 1e-12)

    def fwd(self, x):
        """Instantaneous forward."""
        return self._i.fwd(np.atleast_1d(np.asarray(x, float)))

    def simple_fwd(self, t0, t1):
        """Simple forward rate from t0 to t1 with accrual t1 - t0 (curve time)."""
        t0, t1 = np.asarray(t0, float), np.asarray(t1, float)
        return (self.df(t0) / self.df(t1) - 1) / (t1 - t0)
