"""eSSVI: fitted alongside SVI-JW on the explainer as a comparison (decision S1 chose SVI-JW), and, one slice at a time, the
replacement for a grid row whose SVI-JW refit fails Durrleman (decision P5)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares


# ------------------------------------------------------------------ eSSVI
def essvi_w(k, theta, rho, eta, gamma):
    phi = eta / (theta ** gamma * (1 + theta) ** (1 - gamma))
    return 0.5 * theta * (1 + rho * phi * k + np.sqrt((phi * k + rho) ** 2 + 1 - rho ** 2))


def fit_essvi(grid):
    """grid: columns T, k, iv. Per-slice theta_j and rho_j, shared eta and gamma (power-law phi)."""
    Ts = np.sort(grid["T"].unique())
    j = np.searchsorted(Ts, grid["T"].values)
    k, iv, Tv = grid.k.values, grid.iv.values, grid["T"].values
    wt = np.where(Tv < 0.05, 0.3, 1.0)
    atm = grid.assign(a=np.abs(grid.k)).sort_values("a").groupby("T").iv.first().reindex(Ts).values
    n = len(Ts)
    x0 = np.r_[atm ** 2 * Ts, np.full(n, -0.6), 1.0, 0.4]
    lo = np.r_[np.full(n, 1e-6), np.full(n, -0.999), 1e-3, 0.01]
    hi = np.r_[np.full(n, 5.0), np.full(n, 0.999), 10.0, 0.99]

    def res(x):
        th, rh, eta, gam = x[:n], x[n:2 * n], x[2 * n], x[2 * n + 1]
        w = essvi_w(k, th[j], rh[j], eta, gam)
        return wt * (np.sqrt(np.maximum(w, 1e-12) / Tv) - iv)

    sol = least_squares(res, x0, bounds=(lo, hi), xtol=1e-12, ftol=1e-12)
    x = sol.x
    p = dict(T=Ts, theta=x[:n], rho=x[n:2 * n], eta=x[2 * n], gamma=x[2 * n + 1])
    p["rmse_bp"] = float(np.sqrt(np.mean((res(x) / wt) ** 2)) * 1e4)
    phi = p["eta"] / (p["theta"] ** p["gamma"] * (1 + p["theta"]) ** (1 - p["gamma"]))
    p["but1"] = float((p["theta"] * phi * (1 + np.abs(p["rho"]))).max())
    p["but2"] = float((p["theta"] * phi ** 2 * (1 + np.abs(p["rho"]))).max())
    kk = np.linspace(-1.5, 1.0, 251)
    W = np.array([essvi_w(kk, th, rh, p["eta"], p["gamma"]) for th, rh in zip(p["theta"], p["rho"])])
    p["calendar_ok"] = bool((np.diff(W, axis=0) >= -1e-12).all())
    p["g_min"] = float(min(g_func(kk, th, rh, p["eta"], p["gamma"]).min() for th, rh in zip(p["theta"], p["rho"])))
    return p


def g_func(k, th, rh, eta, gam, h=1e-4):
    w = essvi_w(k, th, rh, eta, gam)
    w1 = (essvi_w(k + h, th, rh, eta, gam) - essvi_w(k - h, th, rh, eta, gam)) / (2 * h)
    w2 = (essvi_w(k + h, th, rh, eta, gam) - 2 * w + essvi_w(k - h, th, rh, eta, gam)) / h ** 2
    return (1 - k * w1 / (2 * w)) ** 2 - w1 ** 2 / 4 * (1 / w + 0.25) + w2 / 2


def density(k, th, rh, eta, gam):
    w = essvi_w(k, th, rh, eta, gam)
    dm = -k / np.sqrt(w) - np.sqrt(w) / 2
    return g_func(k, th, rh, eta, gam) / np.sqrt(2 * np.pi * w) * np.exp(-dm ** 2 / 2)


# ------------------------------------------------------------------ one slice inside the no-arbitrage bounds (decision P5)
def phi_max(theta, rho):
    """Largest phi with theta phi (1 + |rho|) <= 4 and theta phi^2 (1 + |rho|) <= 4 (Gatheral-Jacquier): no butterfly arbitrage in the slice."""
    a = theta * (1 + abs(rho))
    return min(4 / a, 2 / np.sqrt(a))


def fit_essvi_slice(k, w, shrink=0.999):
    """One slice w(k) = theta/2 (1 + rho phi k + sqrt((phi k + rho)^2 + 1 - rho^2)) fitted to total variance w at the nodes k.
    phi = s * phi_max(theta, rho) with s <= shrink, so the butterfly bounds hold by construction (g >= 0 for every k). Fitted in sqrt(w).
    Returns (theta, rho, phi)."""
    k, w = np.asarray(k, float), np.asarray(w, float)
    iv = np.sqrt(w)                                      # residual in sqrt(w) = vol x sqrt(T): the vol error up to the slice's own sqrt(T)

    def par(x):
        th, rh, s = x
        return th, rh, s * phi_max(th, rh)

    def res(x):
        th, rh, ph = par(x)
        return np.sqrt(np.maximum(_w(k, th, rh, ph), 1e-14)) - iv

    best = None
    i0 = int(np.argmin(np.abs(k)))
    for rho0 in (-0.7, -0.3, 0.0):
        for s0 in (0.3, 0.8):
            x0 = [max(w[i0], 1e-6), rho0, s0]
            sol = least_squares(res, x0, bounds=([1e-8, -0.999, 1e-3], [10.0, 0.999, shrink]), xtol=1e-12, ftol=1e-12)
            if best is None or sol.cost < best.cost:
                best = sol
    return par(best.x)


def _w(k, theta, rho, phi):
    return 0.5 * theta * (1 + rho * phi * k + np.sqrt((phi * k + rho) ** 2 + 1 - rho ** 2))


def essvi_slice_w(k, theta, rho, phi):
    return _w(np.asarray(k, float), theta, rho, phi)


def slice_g(k, theta, rho, phi, h=1e-4):
    """Durrleman's g of the single slice (finite differences, as g_func)."""
    k = np.asarray(k, float)
    w = _w(k, theta, rho, phi)
    w1 = (_w(k + h, theta, rho, phi) - _w(k - h, theta, rho, phi)) / (2 * h)
    w2 = (_w(k + h, theta, rho, phi) - 2 * w + _w(k - h, theta, rho, phi)) / h ** 2
    return (1 - k * w1 / (2 * w)) ** 2 - w1 ** 2 / 4 * (1 / w + 0.25) + w2 / 2
