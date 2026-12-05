"""The Bergomi vol swap and its estimator (decision P3): nu -> 0 gives sqrt(Kvar); the estimator recovers the generator's constants on a history simulated from them."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from randr.pricing import bergomi as bg
from randr.pricing import bergomi_fit as bf
from randr.pricing.varswap import replicate

sys.path.insert(0, str(Path(__file__).parent))
from test_pricing import Stub  # noqa: E402

# the generator's constants (data/_generator_truth/params.json, SX5E)
TRUE = dict(k1=9.537, k2=0.4028, theta=0.2841, rho12=0.2079, nu=1.12, rho_sv=-0.7155)
TEN = np.array([0.019178, 1 / 12, 1 / 6, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0])
EXPIRY = 1.0


def _strip(m, T):
    s = m.surfaces["INDEX.SX5E"]
    return bg.xi0_strip(s, lambda x: float(m.index_fwd("INDEX.SX5E", [x])[0]), T), s


def _b(nu):
    return bg.Bergomi(TRUE["k1"], TRUE["k2"], TRUE["theta"], TRUE["rho12"], nu, TRUE["rho_sv"])


def test_zero_vol_of_vol_gives_the_square_root_of_the_variance_strike():
    m = Stub(sigma=0.25)
    strip, s = _strip(m, EXPIRY)
    kvar = replicate(s, float(m.index_fwd("INDEX.SX5E", [EXPIRY])[0]), EXPIRY)[0]
    fair, se = bg.vol_swap_fair(strip, _b(1e-9), EXPIRY, 2 ** 12, 1)
    assert fair == pytest.approx(np.sqrt(kvar), rel=1e-9) and se < 1e-9


def test_vol_swap_is_below_the_variance_strike_by_the_convexity_and_the_variance_is_a_martingale():
    m = Stub(sigma=0.25)
    strip, s = _strip(m, EXPIRY)
    kvar = strip[1][-1] / EXPIRY
    I = bg.integrated_variance(strip, _b(TRUE["nu"]), EXPIRY, 2 ** 16, 7)
    assert I.mean() == pytest.approx(kvar, rel=5e-3)                           # E[I] is the replicated variance, whatever nu
    fair, se = bg.vol_swap_fair(strip, _b(TRUE["nu"]), EXPIRY, 2 ** 16, 7)
    conv = np.sqrt(kvar) - fair
    assert 0.0010 < conv < 0.0035 and conv > 3 * se                     # 0.16 vol points at nu 1.12 and 1Y (the study: 0.16 to 0.23 at 23 percent vol)
    assert bg.vol_swap_fair(strip, _b(2 * TRUE["nu"]), EXPIRY, 2 ** 16, 7)[0] < fair   # more vol of vol, more convexity
    assert bg.vol_swap_fair(strip, _b(TRUE["nu"]), EXPIRY, 2 ** 16, 7, w=1.0, rv=0.09)[0] == pytest.approx(0.3)   # everything observed


def _history(n, seed, p=TRUE, xi0=0.04, q=40):
    """ATM total variance by bucket (cumulative) and index log returns, simulated from the model with constants p (stationary start, noise-free)."""
    rng = np.random.default_rng(seed)
    k = np.array([p["k1"], p["k2"]]); th, r = p["theta"], p["rho12"]
    al = 1 / np.sqrt((1 - th) ** 2 + th ** 2 + 2 * r * th * (1 - th)); c = p["nu"] * al
    L = np.linalg.cholesky([[1, r], [r, 1]]); dt = 1 / 252
    dec, sd = np.exp(-k * dt), np.sqrt((1 - np.exp(-2 * k * dt)) / (2 * k))
    Z = (L @ rng.standard_normal((2, n))).T
    X = np.zeros((n, 2)); x = np.sqrt(1 / (2 * k)) * (L @ rng.standard_normal(2))
    for i in range(n):
        X[i], x = x, dec * x + sd * Z[i]
    T0 = np.r_[0, TEN[:-1]]
    tau = np.array([T0[j] + (np.arange(q) + .5) / q * (TEN[j] - T0[j]) for j in range(len(TEN))])
    comp = 0.5 * c * c * (((1 - th) * np.exp(-k[0] * tau)) ** 2 / (2 * k[0]) + (th * np.exp(-k[1] * tau)) ** 2 / (2 * k[1])
                          + 2 * th * (1 - th) * r * np.exp(-(k[0] + k[1]) * tau) / (k[0] + k[1]))
    y = c * ((1 - th) * X[:, 0, None, None] * np.exp(-k[0] * tau) + th * X[:, 1, None, None] * np.exp(-k[1] * tau))
    theta = np.cumsum(xi0 * np.exp(y - comp).mean(2) * (TEN - T0), axis=1)
    zv = al * ((1 - th) * Z[:, 0] + th * Z[:, 1])
    ret = p["rho_sv"] * zv + np.sqrt(1 - p["rho_sv"] ** 2) * rng.standard_normal(n)
    return theta, np.r_[0.0, ret[:-1]]


def test_the_estimator_recovers_the_generators_constants():
    """3000 noise-free days: the shape to a few percent (rho12, the weakest, to 0.05), nu to 3 percent, rho_sv to 0.03."""
    theta, ret = _history(3000, 2)
    sh, nus = bf.shape([theta], TEN)
    assert sh["k1"] == pytest.approx(TRUE["k1"], rel=0.03) and sh["k2"] == pytest.approx(TRUE["k2"], rel=0.03)
    assert sh["theta"] == pytest.approx(TRUE["theta"], abs=0.02) and sh["rho12"] == pytest.approx(TRUE["rho12"], abs=0.05)
    nu, rsv = bf.nu_rho(theta, TEN, ret, sh)
    assert nu == pytest.approx(TRUE["nu"], rel=0.03) and nus[0] == pytest.approx(nu, rel=1e-9)
    assert rsv == pytest.approx(TRUE["rho_sv"], abs=0.03)
