"""Closed-form benchmarks. They stand in for the barrier and the vol swap until part 4 and stay beside the model values as columns (B7).

Barrier: Reiner-Rubinstein, with the Broadie-Glasserman-Kou shift of the barrier for daily monitoring. Vol swap: the square root of the variance
strike less a convexity term."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

BGK = 0.5825971579390106           # -zeta(1/2) / sqrt(2 pi)


def rr_down_in_put(S, K, H, sigma, T, r, q) -> float:
    """Down-and-in put, strike K above the barrier H, continuous monitoring (Reiner-Rubinstein; Haug's B - C + D)."""
    b = r - q
    mu = (b - 0.5 * sigma ** 2) / sigma ** 2
    sT = sigma * np.sqrt(T)
    N = norm.cdf
    x2 = np.log(S / H) / sT + (1 + mu) * sT
    y1 = np.log(H * H / (S * K)) / sT + (1 + mu) * sT
    y2 = np.log(H / S) / sT + (1 + mu) * sT
    ef, df = np.exp((b - r) * T), np.exp(-r * T)
    h1, h0 = (H / S) ** (2 * (mu + 1)), (H / S) ** (2 * mu)
    B = -S * ef * N(-x2) + K * df * N(-x2 + sT)
    C = -S * ef * h1 * N(y1) + K * df * h0 * N(y1 - sT)
    D = -S * ef * h1 * N(y2) + K * df * h0 * N(y2 - sT)
    return float(B - C + D)


def down_in_put_daily(S, K, H, sigma, T, r, q, days_per_year: int = 252) -> float:
    """The same with daily-close monitoring: the barrier moves away from the spot by exp(-BGK sigma sqrt(dt)). At or below the barrier the put is a vanilla."""
    Hs = H * np.exp(-BGK * sigma / np.sqrt(days_per_year))
    if S <= Hs:
        d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        return float(K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1))
    return rr_down_in_put(S, K, Hs, sigma, T, r, q)


def volswap_fair(kvar: float, frac_remaining: float, var_rel: float) -> float:
    """sqrt(Kvar) - convexity, Var(V) / (8 Kvar^(3/2)) with Var(V) = var_rel Kvar^2 on the part of the variance still to come."""
    return float(np.sqrt(kvar) * (1 - var_rel * frac_remaining ** 2 / 8))
