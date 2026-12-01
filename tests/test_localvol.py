"""Dupire local vol (decision P1): the flat surface returns its vol; on a skewed SVI surface local variance matches finite differences of call prices."""
from __future__ import annotations

import numpy as np
import pytest

from randr.pricing.black import black
from randr.surfaces.grid import GKM, GT
from randr.surfaces.localvol import local_var, local_vol
from randr.surfaces.surface import Surface

S0 = 100.0


def _flat(sig):
    W = np.tile((sig ** 2 * GT)[:, None], (1, GKM.shape[1]))
    return Surface.from_grid(W, lambda T: S0 * np.ones_like(np.asarray(T, float)))


def _skew():
    """A skewed smile, vol 20 percent at the money, falling with strike, growing slowly with the expiry."""
    W = np.empty(GKM.shape)
    for j, T in enumerate(GT):
        k = GKM[j]
        iv = 0.20 + 0.01 * np.log(T / 0.25) - 0.15 * k + 0.15 * k ** 2
        W[j] = iv ** 2 * T
    return Surface.from_grid(W, lambda T: S0 * np.ones_like(np.asarray(T, float)))


def test_flat_surface_has_the_flat_local_vol():
    s = _flat(0.2)
    k, T = np.array([-0.3, -0.1, 0.0, 0.1, 0.25]), np.array([0.2, 0.7, 0.4, 1.5, 0.9])
    assert local_vol(s, k, T) == pytest.approx(0.2, abs=2e-3)


def test_local_variance_matches_finite_differences_of_call_prices():
    """Zero rates and a flat forward: sigma_LV^2 = 2 dC/dT / (K^2 d2C/dK2), calls from the surface by Black."""
    s = _skew()
    C = lambda K, T: black(S0, K, float(s.iv(K, T)), T, 1.0, "C")
    for K, T in ((90.0, 0.7), (100.0, 0.7), (110.0, 1.4), (95.0, 0.15)):
        hT, hK = 1e-3, 0.05
        dT = (C(K, T + hT) - C(K, T)) / hT
        dKK = (C(K + hK, T) - 2 * C(K, T) + C(K - hK, T)) / hK ** 2
        lv = 2 * dT / (K ** 2 * dKK)
        k = np.log(K / S0)
        assert float(local_var(s, k, T)) == pytest.approx(lv, rel=2e-2), (K, T)


def test_local_variance_is_never_negative_and_counts_its_floors():
    s = _skew()
    counts = {}
    lv = local_var(s, np.linspace(-0.8, 0.6, 60), np.full(60, 0.5), counts)
    assert (lv >= 0).all() and set(counts) == {"num_floor", "den_floor"}
