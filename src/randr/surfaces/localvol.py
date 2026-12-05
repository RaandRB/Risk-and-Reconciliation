"""Dupire local variance in Gatheral's total-variance form (decision P1), on the refitted surface of surfaces.surface.

With w(k, T) the total variance at log-moneyness k = ln K/F(T) and y = k:

    sigma_LV^2(k, T) = d_T w / ( 1 - (k/w) w_k + 1/4 (-1/4 - 1/w + k^2/w^2) w_k^2 + 1/2 w_kk )

The T-derivative is at fixed k, which is how Surface.w joins expiries (piecewise linear in T, so d_T w jumps at the expiries
and can be zero where the running maximum flattens a crossed pair). Derivatives are central differences of Surface.w: in k with
step H_K, in T with step H_T (one-sided at the first and last interior step so the piecewise-constant slope is read on the
side the time lies). The numerator is floored at 0 and the denominator at DEN_MIN, the build counts how often each floor binds.

The same construction runs on today's surface and on every scenario surface: a function of a Surface only.
"""
from __future__ import annotations

import numpy as np

H_K = 3e-3
H_T = 1e-5
DEN_MIN = 1e-6


def local_var(surface, k, T, counts: dict | None = None):
    """Local variance (annualised) at log-moneyness k and expiry T (arrays broadcast). counts, if given, collects the floors that bound."""
    k, T = np.broadcast_arrays(np.asarray(k, float), np.asarray(T, float))
    w = surface.w(k, T)
    wk = (surface.w(k + H_K, T) - surface.w(k - H_K, T)) / (2 * H_K)
    wkk = (surface.w(k + H_K, T) - 2 * w + surface.w(k - H_K, T)) / H_K ** 2
    wt = (surface.w(k, T + H_T) - surface.w(k, T)) / H_T           # forward in T: on the slope of the interval the time sits in
    w = np.maximum(w, 1e-12)
    den = 1 - k / w * wk + 0.25 * (-0.25 - 1 / w + k ** 2 / w ** 2) * wk ** 2 + 0.5 * wkk
    if counts is not None:
        counts["num_floor"] = counts.get("num_floor", 0) + int((wt <= 0).sum())
        counts["den_floor"] = counts.get("den_floor", 0) + int((den < DEN_MIN).sum())
    return np.maximum(wt, 0.0) / np.maximum(den, DEN_MIN)


def local_vol(surface, k, T, counts: dict | None = None):
    return np.sqrt(local_var(surface, k, T, counts))
