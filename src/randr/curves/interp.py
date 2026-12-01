"""Interpolation of a zero curve given at pillars (C3): monotone convex (Hagan and West 2006) and log-linear discount
factors (the test reference). Both interpolate y(t) = z(t) t through (0, 0) and the pillars, so both give the same
discount factors at the pillars. Past the last pillar the instantaneous forward is held flat.

Hagan, P. and West, G. (2006). Interpolation methods for curve construction. Applied Mathematical Finance 13(2).
"""
from __future__ import annotations

import numpy as np


class LogLinearDF:
    """Linear in z(t) t, i.e. piecewise flat instantaneous forwards."""

    def __init__(self, t, z):
        self.t, self.z = np.asarray(t, float), np.asarray(z, float)
        self._T = np.r_[0.0, self.t]
        self._Y = np.r_[0.0, self.z * self.t]
        self._fd = np.diff(self._Y) / np.diff(self._T)

    def y(self, x):
        x = np.asarray(x, float)
        inside = np.interp(x, self._T, self._Y)
        return np.where(x > self._T[-1], self._Y[-1] + self._fd[-1] * (x - self._T[-1]), inside)

    def fwd(self, x):
        x = np.asarray(x, float)
        i = np.clip(np.searchsorted(self._T, x, side="right") - 1, 0, len(self._fd) - 1)
        return self._fd[i]


class MonotoneConvex:
    """Hagan-West monotone convex on the discrete forwards f^d_i = (y_i - y_{i-1}) / (t_i - t_{i-1}).

    Node forwards are the length-weighted average of the neighbouring discrete forwards (ends extrapolated by half the
    slope). When every discrete forward is positive, the node forwards are collared to [0, 2 min(f^d_i, f^d_{i+1})],
    which makes every instantaneous forward positive (Hagan-West's positivity step); with negative rates in the data the
    collar is skipped. Inside a segment the forward is f^d_i + g(x), x in [0, 1], with g one of Hagan-West's four
    shapes; the integral of g over the segment is zero, so the pillar discount factors are exactly the inputs.
    """

    def __init__(self, t, z):
        self.t, self.z = np.asarray(t, float), np.asarray(z, float)
        T = np.r_[0.0, self.t]
        Y = np.r_[0.0, self.z * self.t]
        dT = np.diff(T)
        fd = np.diff(Y) / dT
        n = len(fd)
        f = np.empty(n + 1)
        if n == 1:
            f[:] = fd[0]
        else:
            f[1:n] = (dT[:-1] * fd[1:] + dT[1:] * fd[:-1]) / (dT[:-1] + dT[1:])
            f[0] = fd[0] - 0.5 * (f[1] - fd[0])
            f[n] = fd[-1] - 0.5 * (f[n - 1] - fd[-1])
            if (fd > 0).all():
                f[0] = np.clip(f[0], 0, 2 * fd[0])
                f[1:n] = np.clip(f[1:n], 0, 2 * np.minimum(fd[:-1], fd[1:]))
                f[n] = np.clip(f[n], 0, 2 * fd[-1])
        self._T, self._Y, self._dT, self._fd, self._f = T, Y, dT, fd, f

    def _seg(self, x):
        x = np.asarray(x, float)
        i = np.clip(np.searchsorted(self._T, x, side="right") - 1, 0, len(self._fd) - 1)
        u = (x - self._T[i]) / self._dT[i]
        g0 = self._f[i] - self._fd[i]
        g1 = self._f[i + 1] - self._fd[i]
        return x, i, np.clip(u, 0.0, 1.0), g0, g1

    @staticmethod
    def _g(u, g0, g1, integral):
        """g(u) or its integral from 0 to u, Hagan-West's sectors, elementwise."""
        out = np.zeros_like(u)
        eps = 1e-15
        zero = (np.abs(g0) < eps) & (np.abs(g1) < eps)
        s1 = ~zero & (((g0 < 0) & (-0.5 * g0 <= g1) & (g1 <= -2 * g0)) | ((g0 > 0) & (-0.5 * g0 >= g1) & (g1 >= -2 * g0)))
        s2 = ~zero & ~s1 & (((g0 < 0) & (g1 > -2 * g0)) | ((g0 > 0) & (g1 < -2 * g0)))
        s3 = ~zero & ~s1 & ~s2 & (((g0 > 0) & (0 > g1) & (g1 > -0.5 * g0)) | ((g0 < 0) & (0 < g1) & (g1 < -0.5 * g0)))
        s4 = ~zero & ~s1 & ~s2 & ~s3
        with np.errstate(divide="ignore", invalid="ignore"):
            a, b, x = g0[s1], g1[s1], u[s1]
            out[s1] = (a * (x - 2 * x**2 + x**3) + b * (-x**2 + x**3)) if integral else (a * (1 - 4 * x + 3 * x**2) + b * (-2 * x + 3 * x**2))
            a, b, x = g0[s2], g1[s2], u[s2]
            eta = (b + 2 * a) / (b - a)
            r = np.maximum(x - eta, 0.0)
            out[s2] = (a * x + (b - a) * r**3 / (3 * (1 - eta) ** 2)) if integral else (a + (b - a) * (r / (1 - eta)) ** 2)
            a, b, x = g0[s3], g1[s3], u[s3]
            eta = 3 * b / (b - a)
            r = np.maximum(eta - x, 0.0)
            out[s3] = (b * x + (a - b) * eta / 3 * (1 - (r / eta) ** 3)) if integral else (b + (a - b) * (r / eta) ** 2)
            a, b, x = g0[s4], g1[s4], u[s4]
            eta = b / (b + a)
            A = -a * b / (a + b)
            lo = x < eta
            rl = np.maximum(eta - x, 0.0)
            rh = np.maximum(x - eta, 0.0)
            if integral:
                left = A * x + (a - A) * eta / 3 * (1 - (rl / eta) ** 3)
                right = A * x + (a - A) * eta / 3 + (b - A) * rh**3 / (3 * (1 - eta) ** 2)
            else:
                left = A + (a - A) * (rl / eta) ** 2
                right = A + (b - A) * (rh / (1 - eta)) ** 2
            out[s4] = np.where(lo, left, right)
        return np.nan_to_num(out)

    def y(self, x):
        x, i, u, g0, g1 = self._seg(x)
        inside = self._Y[i] + self._dT[i] * (self._fd[i] * u + self._g(u, g0, g1, True))
        return np.where(x > self._T[-1], self._Y[-1] + self._f[-1] * (x - self._T[-1]), inside)

    def fwd(self, x):
        x, i, u, g0, g1 = self._seg(x)
        return np.where(x > self._T[-1], self._f[-1], self._fd[i] + self._g(u, g0, g1, False))


INTERP = {"mc": MonotoneConvex, "loglin": LogLinearDF}
