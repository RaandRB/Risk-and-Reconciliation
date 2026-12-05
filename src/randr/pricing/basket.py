"""The composite basket call by correlated GBM (decision B6, P4): each constituent converted to SEK, FX carried at its forward (no FX vol: V2.5),
each asset's vol read at one strike (its initial level), the correlation held fixed (config/params.yaml, from scripts/build_params.py).
Sobol paths with antithetics (the same numbers for every scenario and bump through ctx.seed) and the geometric basket as a control variate."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import norm, qmc

from .instruments import T_of, df1, iv1

PARAMS = Path("config/params.yaml")


@lru_cache(maxsize=None)
def basket_corr(ids: tuple) -> np.ndarray:
    c = yaml.safe_load(PARAMS.read_text())["basket_corr"]
    order = c["ids"]
    M = np.array(c["matrix"], float)
    ix = [order.index(i) for i in ids]
    return M[np.ix_(ix, ix)]


@dataclass
class BasketResult:
    value: float          # per unit notional, discounted
    se: float
    plain: float          # arithmetic payoff without the control variate
    geo_mc: float         # Monte Carlo mean of the geometric payoff
    geo_exact: float      # its closed form


def geometric_call(logmu: np.ndarray, w, sig, corr, T, K, df) -> float:
    """E[max(G - K, 0)] for G = prod ratio_i^w_i, ratio_i lognormal with mean exp(logmu_i) and vol sig_i."""
    w, sig = np.asarray(w, float), np.asarray(sig, float)
    cov = np.outer(sig, sig) * corr * T
    m = float(w @ (logmu - 0.5 * sig ** 2 * T))
    v = float(w @ cov @ w)
    sv = np.sqrt(v)
    d1 = (m + v - np.log(K)) / sv
    return float(df * (np.exp(m + 0.5 * v) * norm.cdf(d1) - K * norm.cdf(d1 - sv)))


def price(terms, market, state, ctx, corr=None) -> BasketResult:
    """Per unit notional (SEK), discounted."""
    ids = tuple(terms["underlying_ids"])
    w = np.asarray(terms["weights"], float)
    L0 = np.asarray(terms["initial_levels"], float)
    T = T_of(market, terms["expiry"])
    ccy = {"INDEX.SX5E": "EUR", "INDEX.SPX": "USD", "INDEX.OMXS30": "SEK"}
    sek_ois = market.ois("SEK")
    df = df1(sek_ois, T)
    n = len(ids)
    corr = basket_corr(ids) if corr is None else np.asarray(corr, float)
    if ctx.corr_bump:
        corr = corr + ctx.corr_bump * (1.0 - np.eye(n))
    sig, logmu = np.zeros(n), np.zeros(n)
    for i, u in enumerate(ids):
        c = ccy[u]
        sig[i] = iv1(market.surfaces[u], L0[i], T)
        fx_f = 1.0 if c == "SEK" else float(market.fx_fwd("FX.EURSEK" if c == "EUR" else "FX.USDSEK", [T])[0])
        fx_0 = state.fx0[c]
        F = float(market.index_fwd(u, [T])[0])
        logmu[i] = np.log(F * fx_f / (L0[i] * fx_0))               # E[ratio_i] = F_i fx_i(T) / (L_i fx_i(0))
    K = terms["strike"]
    m = int(np.log2(ctx.paths // 2))
    z = norm.ppf(qmc.Sobol(d=n, scramble=True, seed=ctx.seed).random_base2(m))
    z = np.vstack([z, -z]) @ np.linalg.cholesky(corr).T
    ratio = np.exp(logmu + sig * np.sqrt(T) * z - 0.5 * sig ** 2 * T)
    arith = np.maximum(ratio @ w - K, 0.0)
    geo = np.maximum(np.exp(np.log(ratio) @ w) - K, 0.0)
    gx = geometric_call(logmu, w, sig, corr, T, K, 1.0)
    beta = np.cov(arith, geo)[0, 1] / geo.var()
    cv = arith - beta * (geo - gx)
    half = len(cv) // 2
    pair = 0.5 * (cv[:half] + cv[half:])
    se = float(pair.std(ddof=1) / np.sqrt(half))
    return BasketResult(float(df * cv.mean()), float(df * se), float(df * arith.mean()), float(df * geo.mean()), float(df * gx))


def basket(terms, market, state, ctx) -> float:
    """SEK per position (notional times the per-unit value)."""
    return terms["notional"] * price(terms, market, state, ctx).value
