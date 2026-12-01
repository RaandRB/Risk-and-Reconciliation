"""Variance and volatility swaps by Carr-Madan replication on the surface (B7)."""
from __future__ import annotations

import datetime as dt

import numpy as np

from randr.conventions.calendar import calendar

from .black import black
from .closed import volswap_fair
from .instruments import CAL, T_of, df1

LO, HI = 0.6, 1.4            # the share of the strike from outside these moneyness is reported


def replicate(surface, F: float, T: float, n: int = 4000):
    """Expected variance (decimal, annualised) over [0, T] from the log contract: (2/T) (int_0^F P/K^2 dK + int_F^inf C/K^2 dK) on forward prices.
    Returns (kvar, share of it from strikes outside 60 to 140 percent of F). Strikes run from F/6 to 6 F (nodes dense near F)."""
    k = np.linspace(np.log(1 / 6), np.log(6), n)             # integrate in log strike: dK = K dk
    K = F * np.exp(k)
    sig = np.sqrt(surface.w(k, T) / T)
    wtrap = np.full(n, k[1] - k[0]); wtrap[[0, -1]] /= 2
    otm = np.where(K < F, black(F, K, sig, T, 1.0, "P"), black(F, K, sig, T, 1.0, "C"))
    part = otm / K * wtrap                                     # (price / K^2) dK = price / K dk
    kvar = 2 / T * part.sum()
    out = (K < LO * F) | (K > HI * F)
    return float(kvar), float(part[out].sum() / part.sum())


def _count(cal, a, b) -> int:
    """Business days in (a, b]: the observations of a swap that starts on a and ends on b."""
    d, k = a, 0
    while d < b:
        d += dt.timedelta(days=1)
        k += cal.is_open(d)
    return k


def _legs(terms, market, state):
    T = T_of(market, terms["expiry"])
    N = _count(calendar(CAL[terms["ccy"]]), terms["start_date"], terms["expiry"])
    sq, n = state.var.get(terms["id"], (0.0, 0))
    return terms["underlying_id"], T, N, sq, n


def fair_variance(terms, market, state, ctx):
    """(fair strike variance now, replicated variance of the rest, share from outside 60-140 percent) with the observed part blended in:
    (n/N) RV + (1 - n/N) Krep, RV the realised variance annualised on 252."""
    u, T, N, sq, n = _legs(terms, market, state)
    ann = terms.get("annualisation", 252)
    rv = sq * ann / n if n else 0.0
    if T <= 0 or n >= N:
        return rv, 0.0, 0.0, 1.0
    F = float(market.index_fwd(u, [T])[0])
    krep, share = replicate(market.surfaces[u], F, T)
    w = n / N
    return w * rv + (1 - w) * krep, krep, share, w


def variance_swap(terms, market, state, ctx) -> float:
    """Per unit of quantity, in the swap's currency: N_var (Kfair - Kstrike^2) discounted, N_var = vega / (2 K_vol) per variance point (vol points squared)."""
    kf, _, _, _ = fair_variance(terms, market, state, ctx)
    T = T_of(market, terms["expiry"])
    df = df1(market.ois(terms["ccy"]), max(T, 0.0))
    nvar = terms["vega_notional"] / (2 * terms["strike_vol"] * 100)
    return float(nvar * 1e4 * (kf - terms["strike_vol"] ** 2) * df)


def vol_swap(terms, market, state, ctx) -> float:
    """Benchmark: sqrt(Kfair) less the convexity on the part still to come, against the strike vol (part 4 replaces it with the Bergomi value)."""
    kf, _, _, w = fair_variance(terms, market, state, ctx)
    T = T_of(market, terms["expiry"])
    df = df1(market.ois(terms["ccy"]), max(T, 0.0))
    return float(terms["vega_notional"] * 100 * (volswap_fair(kf, 1 - w, ctx.var_rel) - terms["strike_vol"]) * df)
