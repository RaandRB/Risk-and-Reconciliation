"""Black-Scholes in forward form: price = df (F N(d1) - K N(d2))."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def black(F, K, sigma, T, df, cp: str = "C"):
    F, K, sigma, T = (np.asarray(x, float) for x in (F, K, sigma, T))
    s = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * s * s) / s
    d2 = d1 - s
    call = df * (F * norm.cdf(d1) - K * norm.cdf(d2))
    return call if cp == "C" else call - df * (F - K)
