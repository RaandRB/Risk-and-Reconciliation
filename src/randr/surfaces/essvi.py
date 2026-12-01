"""eSSVI: fitted alongside SVI-JW on the explainer as a comparison only (decision S1 chose SVI-JW)."""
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
