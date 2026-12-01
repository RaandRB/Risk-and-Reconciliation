"""SVI-JW: parameter maps invert, a fit recovers a known smile, the controlled reading has no calendar arbitrage,
and the normalised Black price behaves like a call price."""
from __future__ import annotations

import numpy as np
import pandas as pd

from randr.surfaces.svi import call_n, fit_svi_jw, jw_to_raw, otm_n, raw_to_jw, svi_raw, svi_w, w_from_call

RAW = [(0.25, (0.002, 0.04, -0.6, 0.02, 0.10)), (1.0, (0.010, 0.08, -0.5, 0.05, 0.20))]


def test_jw_raw_round_trip():
    for t, raw in RAW:
        assert np.allclose(jw_to_raw(t, *raw_to_jw(t, *raw)), raw, atol=1e-12)


def _grid():
    k = np.linspace(-0.4, 0.3, 15)
    return pd.concat([pd.DataFrame(dict(T=t, k=k, iv=np.sqrt(svi_raw(k, *raw) / t))) for t, raw in RAW])


def test_fit_recovers_known_smile():
    fit = fit_svi_jw(_grid())
    assert fit["rmse_bp"] < 0.01                     # below a hundredth of a vol basis point
    assert fit["g_min"] >= 0 and fit["calendar_ok"]


def test_reading_is_calendar_free_and_matches_slices():
    fit = fit_svi_jw(_grid())
    k = np.linspace(-1.5, 1.0, 51)
    T = np.linspace(0.05, 3.0, 40)
    W = svi_w(fit, k[None, :], T[:, None])
    assert (np.diff(W, axis=0) >= -1e-14).all()
    kq = np.linspace(-0.4, 0.3, 15)                  # inside the quotes the reading is the fitted slice
    assert np.allclose(svi_w(fit, kq, 1.0), svi_raw(kq, *RAW[1][1]), atol=1e-6)


def test_call_price_decreasing_convex_and_invertible():
    k = np.linspace(-1, 1, 201)
    c = call_n(k, 0.04)
    dK = np.diff(np.exp(k))
    assert (np.diff(c) < 0).all() and (np.diff(np.diff(c) / dK) > -1e-12).all()
    assert np.allclose(w_from_call(k, c), 0.04, atol=1e-10)
    assert np.allclose(otm_n(k, 0.04), np.where(k < 0, c - (1 - np.exp(k)), c), atol=1e-14)
