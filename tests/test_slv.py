"""Stochastic local volatility by particles (decision P2): the calibration check (vanillas reprice), the pure local vol limit against the closed form, and CRN."""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pytest

from randr.pricing import slv
from randr.pricing.closed import down_in_put_daily
from randr.surfaces.grid import NWING

sys.path.insert(0, str(Path(__file__).parent))
from test_localvol import S0, _skew  # noqa: E402
from test_pricing import D0, Stub  # noqa: E402

RHO, XI, KAPPA = -0.6, 1.1, 9.5
PATHS = 2 ** 15
CORE = slice(NWING, NWING + 17)          # the 17 core nodes of each grid row (standardised moneyness -2 to 2)
VANILLA_BOUND = 0.0045                   # 0.45 vol points on the core nodes: measured 0.22 at eta 0 and 0.21 at eta 0.5 (32768 paths, 1Y, mild skew); 0.43 on the grid of the edge-secant wing extrapolation (audit H1)


def _terms(K=100.0, H=75.0, T_days=365):
    return dict(id="B", underlying_id="INDEX.SX5E", expiry=D0 + dt.timedelta(days=T_days), strike=K, barrier=H, quantity=1.0, ccy="EUR")


def test_flat_surface_pure_local_vol_barrier_is_within_three_standard_errors_of_rr_bgk():
    r, sig = 0.03, 0.2
    m = Stub(sigma=sig, r=r)
    t = _terms()
    u, T, n, lnF = slv._setup(t, m, None)
    lev = slv.calibrate(m.surfaces[u], lnF, T, RHO, XI, KAPPA, 0.0, PATHS, 60, 1)
    v, se = slv.put_price(S0, 100.0, 75.0, T, lnF, np.exp(-r * T), lev, RHO, XI, KAPPA, 0.0, PATHS, 1)
    assert abs(v - down_in_put_daily(S0, 100.0, 75.0, sig, T, r, 0.0)) < 3 * se


@pytest.mark.parametrize("eta", [0.0, 0.5])
def test_the_calibrated_model_reprices_the_grids_vanillas(eta):
    s, n = _skew(), 252
    lnF = np.full(n + 1, np.log(S0))
    lev = slv.calibrate(s, lnF, 1.0, RHO, XI, KAPPA, eta, PATHS, 60, 3)
    err = slv.vanilla_errors(lev, s, lnF, RHO, XI, KAPPA, eta, PATHS, 3)[:4, CORE]                # the four tenors up to 1Y
    assert np.isfinite(err).all() and np.abs(err).max() < VANILLA_BOUND


def test_eta_moves_the_barrier_which_the_vanillas_do_not_pin():
    m = Stub(sigma=0.2, r=0.03)
    u, T, n, lnF = slv._setup(_terms(), m, None)
    price = lambda eta: slv.put_price(S0, 100.0, 75.0, T, lnF, np.exp(-0.03 * T), slv.calibrate(m.surfaces[u], lnF, T, RHO, XI, KAPPA, eta, PATHS, 60, 1),
                                      RHO, XI, KAPPA, eta, PATHS, 1)[0]
    assert abs(price(1.0) - price(0.0)) > 0.02          # the barrier is not pinned by the vanillas: eta matters


def test_the_same_seed_and_leverage_give_the_same_price_common_random_numbers():
    m = Stub(sigma=0.2, r=0.03)
    t = _terms()
    u, T, n, lnF = slv._setup(t, m, None)
    lev = slv.calibrate(m.surfaces[u], lnF, T, RHO, XI, KAPPA, 0.5, PATHS, 60, 1)
    a = slv.put_price(S0, 100.0, 75.0, T, lnF, 0.97, lev, RHO, XI, KAPPA, 0.5, PATHS, 1)
    b = slv.put_price(S0, 100.0, 75.0, T, lnF, 0.97, lev, RHO, XI, KAPPA, 0.5, PATHS, 1)
    assert a == b
