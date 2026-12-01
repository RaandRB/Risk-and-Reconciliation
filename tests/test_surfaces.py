"""SVI-JW: parameter maps invert, a fit recovers a known smile, the controlled reading has no calendar arbitrage,
and the normalised Black price behaves like a call price."""
from __future__ import annotations

import numpy as np
import pandas as pd

from randr.surfaces.grid import GKM, GT, I0, grid_ok
from randr.surfaces.surface import Surface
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


# ------------------------------------------------------------------ Surface.from_grid (decision P1)
def _svi_grid():
    """A grid that is exactly SVI per tenor row, with total variance rising in T and a skew."""
    return np.array([svi_raw(GKM[j], 0.02 * T, 0.12 * np.sqrt(T), -0.6, 0.0, 0.25 * np.sqrt(T)) for j, T in enumerate(GT)])


def test_from_grid_recovers_an_svi_grid():
    W = _svi_grid()
    s = Surface.from_grid(W)
    assert grid_ok(W)
    assert s.kinds == ["svi"] * 5 and s.n_fallback == 0 and s.n_cross == 0
    assert np.abs(s.refit_error()).max() < 1e-6                                       # a vol point is 1e-2: this is a hundredth of a basis point


def test_join_in_T_is_linear_in_total_variance_between_slices_and_never_falls():
    s = Surface.from_grid(_svi_grid())
    k = np.array([-0.2, 0.0, 0.15])
    mid = (GT[1] + GT[2]) / 2
    assert np.allclose(s.w(k, mid), (s.w(k, GT[1]) + s.w(k, GT[2])) / 2)                # halfway in T is halfway in w
    T = np.linspace(0.02, 4.0, 200)
    assert (np.diff(s.w(k[None, :], T[:, None]), axis=0) >= -1e-14).all()               # no calendar arbitrage at any k, inside or outside the grid
    j = s.t_jumps()
    assert j.shape == (3, 1) and (j >= 0).all()                                         # the jump in dw/dT at the three interior expiries, reported


def test_a_slice_that_fails_durrleman_falls_back_to_its_grid_row():
    W = _svi_grid()
    W[2] = W[2][I0] + 1.0 * np.abs(GKM[2]) * 0.5                                        # a V with a cusp at the money: the fitted SVI has a negative density (the grid itself fails the static check, as a pre-repair grid can)
    s = Surface.from_grid(W)
    assert s.kinds == ["svi", "svi", "grid", "svi", "svi"] and s.n_fallback == 1
    assert np.allclose(s.w(GKM[2], GT[2]), W[2])                                         # a fallback slice passes through its grid nodes
    assert np.isfinite(s.w(np.linspace(-3, 3, 40), GT[2])).all()
    assert np.allclose(s.refit_error()[[0, 1]], 0, atol=1e-3)                            # earlier slices are unaffected (later ones are lifted to the V's running maximum)
