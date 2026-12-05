"""Stochastic local volatility by the particle method (decision P2; walkthrough docs/notes/2026-12-01-slv-particle-method.md).

    dS/S = (r - q) dt + L(t, S) sqrt(V) dW^S,   dV = kappa (1 - V) dt + eta xi sqrt(V) dW^V,   d<W^S, W^V> = rho dt,   V_0 = 1

V is the variance relative to its mean, so L carries the level and L^2 E[V | S] = sigma_LV^2 (Dupire, surfaces.localvol) makes the model reprice the
grid's vanillas. Daily steps; the conditional expectation is the mean of V in 'bins' equal-count bins of ln S, put at the bin's mean ln S and
interpolated linearly (flat beyond the outer bins); one forward pass calibrates L, a second pass on independent normals prices (pricing on the
calibration particles would bias the price: the noise of L and of the payoff would be the same draws). Both passes use antithetic normals from a
seed, so a scenario and its base share their random numbers (common random numbers).

The mapping from the Bergomi parameters (pricing.bergomi) to the Heston part, written once:
 * rho = rho_sv, the spot-vol correlation of the history estimate;
 * xi: Bergomi's nu is the instantaneous vol of ln of the variance, d v / v = nu dW, while Heston's relative variance has d V / V = xi / sqrt(V) dW. The two
   match at V = 1, the short end where the history estimate lives, so xi = nu; eta in [0, 1] scales it (eta = 0 is the pure local vol: V stays 1);
 * kappa = k1, the fast factor, because the short end of variance of variance is what xi was matched on.
V steps by full truncation (V+ = max(V, 0) in the diffusions), the spot by a log-Euler step that uses the leverage at its own spot. Barrier: daily closes
at or below the barrier knock the put in (the Monte Carlo monitors daily, so it needs no BGK shift, which belongs to the closed-form benchmark).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from randr.surfaces.localvol import local_vol

from .bergomi import load_bergomi
from .black import black
from .instruments import T_of, df1

STEPS_PER_YEAR = 252
KG = np.linspace(-1.6, 1.2, 141)           # log-moneyness grid the local vol is tabulated on (the barrier sits near -0.3)


@dataclass
class Leverage:
    """The calibrated leverage: at step i, L at ln S = x[i] (bin means) is L[i]; t[i] = i dt."""
    dt: float
    x: np.ndarray            # steps x bins
    L: np.ndarray            # steps x bins
    n_bins_used: int = 0
    seconds: float = 0.0


def _tab(surface, ts, counts=None):
    """sigma_LV at the midpoint of each step on the grid KG: steps x len(KG)."""
    tm = np.maximum(ts, 1e-6)[:, None]
    return local_vol(surface, KG[None, :], tm, counts)


def calibrate(surface, lnF, T, rho, xi, kappa, eta, paths, bins, seed, steps=None, counts=None) -> Leverage:
    """One forward pass on 'paths' particles. lnF: ln forward at the n+1 step times (spot first)."""
    n = steps or max(int(np.ceil(T * STEPS_PER_YEAR)), 1)
    dt = T / n
    t0 = time.perf_counter()
    ts = (np.arange(n) + 0.5) * dt
    loc = _tab(surface, ts, counts)
    half = paths // 2
    rng = np.random.default_rng(seed)
    x = np.full(2 * half, lnF[0])
    V = np.ones(2 * half)
    X, Lv = np.zeros((n, bins)), np.zeros((n, bins))
    vol_of_var = eta * xi
    for i in range(n):
        Vp = np.maximum(V, 0.0)
        order = np.argsort(x, kind="stable")
        xs, vs = x[order], Vp[order]
        cuts = np.linspace(0, len(xs), bins + 1).astype(int)
        cx = np.add.reduceat(xs, cuts[:-1]) / np.diff(cuts)
        cv = np.add.reduceat(vs, cuts[:-1]) / np.diff(cuts)
        cx = np.maximum.accumulate(cx + 1e-12 * np.arange(bins))
        sig = np.interp(cx - lnF[i], KG, loc[i])
        Lc = sig / np.sqrt(np.maximum(cv, 1e-8))
        X[i], Lv[i] = cx, Lc
        Lp = np.interp(x, cx, Lc)
        z = rng.standard_normal((2, half))
        zs, zp = np.concatenate([z[0], -z[0]]), np.concatenate([z[1], -z[1]])
        zv = rho * zs + np.sqrt(1 - rho ** 2) * zp
        x = x + (lnF[i + 1] - lnF[i]) - 0.5 * Lp ** 2 * Vp * dt + Lp * np.sqrt(Vp * dt) * zs
        V = V + kappa * (1 - V) * dt + vol_of_var * np.sqrt(Vp * dt) * zv
    return Leverage(dt, X, Lv, bins, time.perf_counter() - t0)


def simulate(lev: Leverage, lnF, rho, xi, kappa, eta, paths, seed, barrier_ln=None, record=()):
    """The pricing pass: independent normals from seed + 1. Returns (final ln S, knocked flags, {step: ln S}) on 'paths' paths."""
    n = len(lev.x)
    dt = lev.dt
    half = paths // 2
    rng = np.random.default_rng(seed + 1)
    x = np.full(2 * half, lnF[0])
    V = np.ones(2 * half)
    knocked = np.zeros(2 * half, bool)
    rec = {}
    vol_of_var = eta * xi
    for i in range(n):
        Vp = np.maximum(V, 0.0)
        Lp = np.interp(x, lev.x[i], lev.L[i])
        z = rng.standard_normal((2, half))
        zs, zp = np.concatenate([z[0], -z[0]]), np.concatenate([z[1], -z[1]])
        zv = rho * zs + np.sqrt(1 - rho ** 2) * zp
        x = x + (lnF[i + 1] - lnF[i]) - 0.5 * Lp ** 2 * Vp * dt + Lp * np.sqrt(Vp * dt) * zs
        V = V + kappa * (1 - V) * dt + vol_of_var * np.sqrt(Vp * dt) * zv
        if barrier_ln is not None:
            knocked |= x <= barrier_ln
        if i + 1 in record:
            rec[i + 1] = x.copy()
    return x, knocked, rec


def heston_part(b, eta):
    """(rho, xi, kappa) from the Bergomi parameters, as in the module docstring."""
    return b.rho_sv, b.nu, b.k1


def put_price(S0, K, H, T, lnF, df, lev, rho, xi, kappa, eta, paths, seed):
    """(value, standard error) of the down-and-in put per unit, discounted. df: discount to T."""
    x, ko, _ = simulate(lev, lnF, rho, xi, kappa, eta, paths, seed, np.log(H))
    pay = np.where(ko, np.maximum(K - np.exp(x), 0.0), 0.0)
    return float(df * pay.mean()), float(df * pay.std(ddof=1) / np.sqrt(len(pay)))


def _setup(terms, market, ctx):
    u = terms["underlying_id"]
    T = T_of(market, terms["expiry"])
    n = (ctx.steps if ctx is not None else None) or max(int(np.ceil(T * STEPS_PER_YEAR)), 1)
    tt = np.linspace(0, T, n + 1)
    lnF = np.log(np.asarray(market.index_fwd(u, tt), float))
    lnF[0] = np.log(market.snap.spots[u])
    return u, T, n, lnF


def barrier(terms, market, state, ctx, pid=None) -> float:
    """Down-and-in put per unit of quantity in the instrument's currency under SLV, calibrated on the market's surface (M1) unless ctx.frozen_leverage
    holds one. Once knocked in it is a vanilla put, priced at the surface (which the calibrated model reproduces)."""
    from .instruments import barrier as bench
    T = T_of(market, terms["expiry"])
    if T <= 0 or state.knocked.get(terms["id"], False):
        return bench(terms, market, state, ctx, pid)
    u, T, n, lnF = _setup(terms, market, ctx)
    b = ctx.bergomi or load_bergomi(u, market.date)
    rho, xi, kappa = heston_part(b, ctx.eta)
    lev = ctx.frozen_leverage or calibrate(market.surfaces[u], lnF, T, rho, xi, kappa, ctx.eta, ctx.paths, ctx.bins, ctx.seed, steps=n)
    v, _ = put_price(market.snap.spots[u], terms["strike"], terms["barrier"], T, lnF, df1(market.ois(terms["ccy"]), T), lev, rho, xi, kappa, ctx.eta, ctx.paths, ctx.seed)
    return terms["quantity"] * v


def vanilla_errors(lev: Leverage, surface, lnF, rho, xi, kappa, eta, paths, seed):
    """Model implied vol minus the surface's, in vol (decimal), at every grid node (5 x 25), from the pricing pass: the OTM option at each
    node by Monte Carlo, inverted with Black on the model's forward. NaN where the option is worth less than 1e-5 of the forward (the inversion is noise)."""
    from scipy.optimize import brentq

    from randr.surfaces.grid import GKM, GT
    steps = {int(round(T * len(lev.x) / (len(lev.x) * lev.dt))): j for j, T in enumerate(GT) if T <= len(lev.x) * lev.dt + 1e-9}
    _, _, rec = simulate(lev, lnF, rho, xi, kappa, eta, paths, seed, None, tuple(steps))
    out = np.full(GKM.shape, np.nan)
    for i, j in steps.items():
        S = np.exp(rec[i])
        F = float(S.mean())                                                # the model's own forward: removes the Monte Carlo drift error from the smile
        for a, k in enumerate(GKM[j]):
            K = F * np.exp(k)
            p = np.maximum(K - S, 0).mean() if k < 0 else np.maximum(S - K, 0).mean()
            if p < 1e-5 * F:
                continue
            cp = "P" if k < 0 else "C"
            try:
                iv = brentq(lambda s: float(black(F, K, s, GT[j], 1.0, cp)) - p, 1e-3, 3.0)
            except ValueError:
                continue
            out[j, a] = iv - float(np.sqrt(surface.w(k, GT[j]) / GT[j]))
    return out
