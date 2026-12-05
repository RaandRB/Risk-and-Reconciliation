"""The volatility swap by 2-factor Bergomi Monte Carlo (decisions P3, M2).

Forward variance xi_t(u) = xi_0(u) exp(nu alpha [(1-th) e^{-k1 (u-t)} X1_t + th e^{-k2 (u-t)} X2_t] - 1/2 nu^2 alpha^2 Var_t(u)), X_i Ornstein-Uhlenbeck
with unit vol and correlation rho12, alpha = 1 / sqrt((1-th)^2 + th^2 + 2 rho12 th (1-th)) so that nu is the instantaneous vol of ln xi. The instantaneous
variance is v_t = xi_t(t). Same constants and the same alpha as the generator (marketdata.simulate), so the estimator in bergomi_fit can be tested against
its truth.

xi_0(u) is read off the surface's variance swap strip: Kvar(T) T is the integrated variance to T (varswap.replicate, today's or a scenario's surface), and
xi_0 is its slope (linear between the grid expiries and the swap's expiry). The shape (k1, k2, th, rho12) and nu are held fixed in scenarios (M2), so a
scenario moves the price only through xi_0.

Vol swap payoff sqrt(w RV + (1-w) I / T): I = int_0^T v dt over the part still to come, RV the realised variance so far, w its share of the observations. The
integral is stepped daily, each step carrying the average of xi_0 over it times the martingale exp(Y - Var Y / 2), so E[I] is exactly T Kvar and nu -> 0 gives
sqrt(Kvar) with no discretisation error. Antithetic normals from one seed: the same numbers for a scenario and its base (common random numbers).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from randr.surfaces.grid import GT

from .varswap import replicate

PARAMS = Path("config/params.yaml")
STEPS_PER_YEAR = 252


@dataclass(frozen=True)
class Bergomi:
    k1: float
    k2: float
    theta: float
    rho12: float
    nu: float
    rho_sv: float

    @property
    def alpha(self) -> float:
        th, r = self.theta, self.rho12
        return 1 / np.sqrt((1 - th) ** 2 + th ** 2 + 2 * r * th * (1 - th))


@lru_cache(maxsize=None)
def _file():
    return yaml.safe_load(PARAMS.read_text())["bergomi"]


def load_bergomi(uid: str, date) -> Bergomi:
    """The shape (estimated once) with the nu and rho_sv of the last monthly estimate made before `date` (point in time, P3); the first one
    before any is used if date precedes the table."""
    f = _file()
    rows = sorted(f["monthly"][uid], key=lambda r: r["asof"])
    d = str(np.datetime64(date, "D"))
    ok = [r for r in rows if r["asof"] < d] or rows[:1]
    r = ok[-1]
    s = f["shape"]
    return Bergomi(s["k1"], s["k2"], s["theta"], s["rho12"], r["nu"], r["rho_sv"])


def xi0_strip(surface, fwd, T: float):
    """(times, cumulative integrated variance) at 0, the grid expiries inside (0, T) and T: the variance swap strip of the surface. fwd: T -> forward."""
    ts = np.r_[0.0, GT[GT < T], T]
    V = np.r_[0.0, [t * replicate(surface, float(fwd(t)), float(t))[0] for t in ts[1:]]]
    return ts, np.maximum.accumulate(V)


def ou_loads(b: Bergomi, t: np.ndarray):
    """sd of exp(nu alpha [(1-th) X1 + th X2] ) exponent at time t and the compensator Var_t, from the OU covariances starting at 0."""
    k = np.array([b.k1, b.k2]); w = np.array([1 - b.theta, b.theta]); R = np.array([[1, b.rho12], [b.rho12, 1]])
    var = sum(w[i] * w[j] * R[i, j] * (1 - np.exp(-(k[i] + k[j]) * t)) / (k[i] + k[j]) for i in range(2) for j in range(2))
    return var


def integrated_variance(strip, b: Bergomi, T: float, paths: int, seed: int, steps: int | None = None):
    """I / T per path (annualised variance over [0, T]); antithetic pairs. strip from xi0_strip."""
    n = steps or max(int(np.ceil(T * STEPS_PER_YEAR)), 1)
    dt = T / n
    t = np.arange(n + 1) * dt
    Vt = np.interp(t, *strip)
    xi = np.diff(Vt) / dt                                             # average forward variance over each step
    half = paths // 2
    rng = np.random.default_rng(seed)
    X = np.zeros((2, half))
    c = b.nu * b.alpha
    comp = ou_loads(b, t[:-1])
    L = np.linalg.cholesky(np.array([[1, b.rho12], [b.rho12, 1]]))
    ks = np.array([b.k1, b.k2])
    decay = np.exp(-ks * dt)
    sd = np.sqrt((1 - decay ** 2) / (2 * ks))
    acc = np.zeros(2 * half)
    for i in range(n):
        y = c * ((1 - b.theta) * X[0] + b.theta * X[1])
        v = xi[i] * np.exp(y - 0.5 * c * c * comp[i])
        acc[:half] += v
        acc[half:] += xi[i] * np.exp(-y - 0.5 * c * c * comp[i])      # antithetic: X -> -X
        Z = L @ rng.standard_normal((2, half))
        X = decay[:, None] * X + sd[:, None] * Z
    return acc * dt / T


def vol_swap_fair(strip, b: Bergomi, T: float, paths: int, seed: int, w: float = 0.0, rv: float = 0.0, steps: int | None = None):
    """(fair vol, standard error) of the swap with realised variance rv so far (annualised, share w of the observations)."""
    I = integrated_variance(strip, b, T, paths, seed, steps=steps)
    x = np.sqrt(np.maximum(w * rv + (1 - w) * I, 0.0))
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))


def vol_swap(terms, market, state, ctx) -> float:
    """Per unit of quantity in the swap's currency: vega_notional * 100 * (fair vol - strike) * df. ctx.bergomi overrides the stored parameters (tests)."""
    from .instruments import T_of, df1
    from .varswap import fair_variance
    u = terms["underlying_id"]
    T = T_of(market, terms["expiry"])
    df = df1(market.ois(terms["ccy"]), max(T, 0.0))
    _, _, _, w = fair_variance(terms, market, state, ctx)
    sq, n = state.var.get(terms["id"], (0.0, 0))
    rv = sq * terms.get("annualisation", 252) / n if n else 0.0
    if T <= 0 or w >= 1:
        fair = np.sqrt(max(rv, 0.0))
    else:
        b = ctx.bergomi or load_bergomi(u, market.date)
        fair, _ = vol_swap_fair(xi0_strip(market.surfaces[u], lambda x: float(market.index_fwd(u, [x])[0]), T), b, T, ctx.paths, ctx.seed, w, rv, steps=ctx.steps)
    return float(terms["vega_notional"] * 100 * (fair - terms["strike_vol"]) * df)
