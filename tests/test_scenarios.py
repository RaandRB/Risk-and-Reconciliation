"""FHS building blocks: EWMA, PCA ordering, the component-count rule, weighted VaR/ES."""
from __future__ import annotations

import numpy as np

from randr.risk.measures import var_es
from randr.scenarios.fhs import NPC_MAX, ewma_sigma, n_components, pca


def test_ewma_constant_magnitude():
    dx = np.tile([0.01, -0.01], 200)
    path, tomorrow = ewma_sigma(dx)
    assert np.allclose(path, 0.01) and np.isclose(tomorrow, 0.01)


def test_ewma_skips_missing():
    dx = np.r_[np.full(100, 0.01), np.nan, np.full(10, 0.01)]
    path, _ = ewma_sigma(dx)
    assert np.isfinite(path).all()


def test_pca_orders_and_normalises():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((5000, 3)) * [3.0, 1.0, 0.1]
    ev, vec = pca(X)
    assert np.isclose(ev.sum(), 1) and (np.diff(ev) <= 0).all()
    assert abs(vec[0, 0]) > 0.99


def test_component_rule():
    assert n_components(np.array([0.9, 0.05, 0.05])) == 2
    assert n_components(np.array([0.95, 0.05])) == 1
    assert n_components(np.full(20, 0.05)) == NPC_MAX


def test_var_es_equal_weights():
    pnl = np.arange(1, 1001, dtype=float) - 500.5     # -499.5 .. 499.5
    var, es = var_es(pnl, np.full(1000, 1e-3), a=0.01)
    assert 489.5 <= var <= 490.5                      # 10th or 11th worst, depending on float rounding at exactly 1%
    assert np.isclose(es, np.mean(np.arange(490.5, 500.0, 1.0)))   # mean of the 10 worst


# ---- part 5: the filter, the blocks and their weights
import pandas as pd

from randr.scenarios.fhs import BLEND, block_shock, filter_panel, scenario_blocks, stress_window


def test_fhs_gives_z_times_sigma_T_on_a_hand_series():
    dx = pd.DataFrame({"a": np.r_[np.tile([0.01, -0.01], 100), 0.03]}, index=pd.date_range("2020-01-01", periods=201))
    z, sT, flo = filter_panel(dx, lam=0.94, floor_q=0.0)
    path, tomorrow = ewma_sigma(dx.a.values)
    assert np.isclose(sT["a"], tomorrow)
    assert np.isclose(z.a.iloc[-1], 0.03 / path[-1])
    assert np.isclose(block_shock(z.values, np.array([200]), 1, sT.values, flo.values)[0, 0], z.a.iloc[-1] * tomorrow)     # z_h sigma_T


def test_the_floor_binds_where_sigma_is_below_it():
    sgn = np.tile([1, -1], 100)
    x = np.r_[np.full(100, 0.02), np.full(100, 0.002)] * sgn                       # loud, then calm: sigma decays below its 25% quantile
    dx = pd.DataFrame({"a": x}, index=pd.date_range("2020-01-01", periods=200))
    z, sT, flo = filter_panel(dx, floor_q=0.25)
    path, _ = ewma_sigma(x)
    assert path[-1] < flo["a"] < path[5]
    assert np.isclose(z.a.iloc[-1], x[-1] / flo["a"])                              # below the floor: divided by the floor
    assert np.isclose(z.a.iloc[5], x[5] / path[5])                                 # above it: the floor does nothing


def test_block_weights_sum_to_one_with_the_stress_share():
    dates = pd.bdate_range("2018-01-01", periods=1500)
    st = (dates[300], dates[549])
    for H in (1, 5):
        starts, w, is_s = scenario_blocks(dates, H, st)
        assert np.isclose(w.sum(), 1) and np.isclose(w[is_s].sum(), BLEND)
        assert (starts[is_s] >= 300).all() and (starts[is_s] + H - 1 <= 549).all()          # the block lies inside the stress window
        assert (starts[~is_s] + H - 1 <= 1499).all() and len(starts[~is_s]) == 1000 - H + 1


def test_h1_blocks_are_the_one_day_scenarios_and_h_days_follow_the_vol_path():
    rng = np.random.default_rng(1)
    z = rng.standard_normal((30, 2))
    sT, flo = np.array([0.5, 2.0]), np.array([0.1, 0.1])
    one = block_shock(z, np.arange(30), 1, sT, flo)
    assert np.allclose(one, z * sT)                                              # H = 1 is z_h sigma_T for every day
    h = np.array([4])                                                            # H = 3 by hand along the recursion
    s2, tot = sT**2, 0
    for j in range(3):
        s = np.maximum(np.sqrt(s2), flo)
        d = z[4 + j] * s
        tot = tot + d
        s2 = 0.94 * s**2 + 0.06 * d**2
    assert np.allclose(block_shock(z, h, 3, sT, flo, lam=0.94)[0], tot)
    flat = block_shock(z, h, 3, sT, flo, lam=1.0)[0]                             # lambda = 1: flat vol path, the sum of the rescaled days
    assert np.allclose(flat, z[4:7].sum(0) * sT)


def test_stress_window_ends_where_the_rolling_mean_peaks():
    atm = pd.Series(np.r_[np.full(300, 0.2), np.full(250, 0.5), np.full(300, 0.2)], index=pd.bdate_range("2020-01-01", periods=850))
    d0, d1 = stress_window(atm)
    assert d0 == atm.index[300] and d1 == atm.index[549]


def test_garch11_recovers_the_parameters_of_a_simulated_series():
    from randr.scenarios.garch import fit_garch11
    rng = np.random.default_rng(3)
    n, om, a, b = 20000, 2e-6, 0.08, 0.90
    x, s2 = np.empty(n), om / (1 - a - b)
    for i in range(n):
        x[i] = np.sqrt(s2) * rng.standard_normal()
        s2 = om + a * x[i] ** 2 + b * s2
    f = fit_garch11(x)
    assert abs(f["alpha"] - a) < 0.02 and abs(f["beta"] - b) < 0.03
    assert abs(f["omega"] / (1 - f["alpha"] - f["beta"]) / (om / (1 - a - b)) - 1) < 0.25       # long-run variance
    assert np.isclose(f["sigma_T"], np.sqrt(s2), rtol=0.5)


# ---- part 5 on the 1 Dec 2025 snapshot
import pytest

from randr.market.market import build_market
from randr.market.snapshot import load_snapshot
from randr.scenarios.shock import Scenarios, shock
from randr.surfaces.grid import grid_ok

T0 = "2025-12-01"


@pytest.fixture(scope="module")
def snap():
    return load_snapshot(T0)


@pytest.fixture(scope="module")
def sc1(snap):
    return Scenarios(snap, 1)


def test_a_zero_shock_returns_the_same_snapshot_and_the_same_market(snap):
    s2 = shock(snap, {k: 0.0 for k in ("par|EUR.OIS.ESTR|5Y", "spot|INDEX.SX5E", "fx|FX.EURSEK")})
    assert s2 is snap
    a, b = build_market(snap), build_market(s2)
    assert all(np.array_equal(a.fits[c].curve.z, b.fits[c].curve.z) for c in a.fits) and a.z == b.z


def test_shocked_par_quotes_are_repriced_by_the_rebuilt_curve(snap):
    mv = {f"par|{c}|{t}": 7.0 * (-1) ** i for c, (ten, _) in snap.par.items() for i, t in enumerate(ten)}
    s2 = shock(snap, mv)
    assert np.isclose((s2.par["EUR.OIS.ESTR"][1] - snap.par["EUR.OIS.ESTR"][1])[0], 7e-4)
    assert build_market(s2).par_error() < 1e-6                                    # below 0.01 bp


def test_shock_units_and_derived_eurusd_and_zspread(snap):
    s2 = shock(snap, {"spot|INDEX.SX5E": np.log(1.1), "fx|FX.EURSEK": np.log(1.02), "div|INDEX.SX5E|2026": np.log(0.9), "z|" + snap.bonds[0].id: 25.0})
    assert np.isclose(s2.spots["INDEX.SX5E"], 1.1 * snap.spots["INDEX.SX5E"])
    assert np.isclose(s2.fx["FX.EURUSD"], s2.fx["FX.EURSEK"] / s2.fx["FX.USDSEK"])
    assert np.isclose(s2.div_pts["INDEX.SX5E"][2026], 0.9 * snap.div_pts["INDEX.SX5E"][2026])
    m0, m2 = build_market(snap), build_market(s2)
    b = snap.bonds[0].id
    assert np.isclose(m2.z[b] - m0.z[b], 25e-4, atol=1e-10)                       # the bond carries its Z-spread plus the move


def test_weights_and_one_day_blocks_of_the_real_day(sc1):
    assert np.isclose(sc1.weights.sum(), 1) and np.isclose(sc1.weights[sc1.stress].sum(), 0.25)
    assert (~sc1.stress).sum() == 1000 and sc1.days[~sc1.stress][-1] == sc1.days.max()


def test_a_block_takes_the_same_days_for_every_factor(snap):
    s5 = Scenarios(snap, 5, lam=1.0)                      # lambda = 1: the vol path is flat, the block is the sum of five rescaled days
    assert np.isclose(s5.weights.sum(), 1) and np.isclose(s5.weights[s5.stress].sum(), 0.25)
    assert (~s5.stress).sum() == 996 and s5.moves.shape == (len(s5), len(s5.factors))
    sg = np.maximum(s5.sig_T.fillna(0).values, s5.floor.fillna(0).values)
    for i in (0, 500, 995, len(s5) - 1):
        h = s5.starts[i]
        want = np.nan_to_num(s5.z.values[h:h + 5]).sum(0) * sg                  # one start day h, for every factor at once
        assert np.allclose(s5.moves[i], want)


def test_every_scenario_grid_passes_grid_ok(sc1):
    bad = 0
    for i in np.r_[np.flatnonzero(sc1.stress)[::25], np.flatnonzero(~sc1.stress)[::50]]:
        s = sc1.snapshot(int(i))
        bad += sum(not grid_ok(W) for W in s.vols.values())
    assert bad == 0
