"""The market object and the daily batch (decisions A2, A3, A4, P1, S4, M1): a snapshot rebuilt into a market reprices its own quotes,
a point-in-time snapshot does not see a later correction, and every stored grid passes the static check."""
from __future__ import annotations

import numpy as np
import pytest

from randr.canonical import derived
from randr.market.market import build_market
from randr.market.snapshot import load_snapshot
from randr.surfaces.grid import grid_ok

DAY = "2026-11-27"
PAR_TOL = 1e-6                # 0.01 basis point, decimal
DIRTY_TOL = 1e-8              # per 100 nominal
REPAIR_TOL = 1e-10            # call price on a forward of 1 (the grid_ok default): HiGHS runs at a 1e-10 feasibility tolerance (audit M1), so every grid meets it
REFIT_TOL = 0.0025            # vol, see test_stored_grids: surface vs the grid it was built from, per node (25 vol bp)


@pytest.fixture(scope="module")
def mkt():
    return build_market(load_snapshot(DAY))


def test_market_reprices_par_rates_and_bonds(mkt):
    assert mkt.par_error() < PAR_TOL
    assert mkt.snap.bonds and max(abs(mkt.bond_dirty(b.id) - b.dirty) for b in mkt.snap.bonds) < DIRTY_TOL


def test_market_has_a_surface_per_index_close_to_its_grid(mkt):
    assert set(mkt.surfaces) == {"INDEX.SX5E", "INDEX.SPX", "INDEX.OMXS30"}
    for u, s in mkt.surfaces.items():
        assert np.abs(s.refit_error()).max() < REFIT_TOL, u
        assert mkt.index_fwd(u, [1.0])[0] < mkt.snap.spots[u] * np.exp(0.06)          # a forward is finite and sane


def test_point_in_time_snapshot_does_not_see_a_later_correction():
    """FX.USDSEK on 25 Jul 2023 was printed 9.527435 and corrected to 9.40214 on 27 Jul (quality/corrections)."""
    pair = "FX.USDSEK"
    first = load_snapshot("2023-07-25", as_of="2023-07-26", vols=False).fx[pair]
    after = load_snapshot("2023-07-25", as_of="2023-07-27", vols=False).fx[pair]
    final = load_snapshot("2023-07-25", vols=False).fx[pair]
    assert first == pytest.approx(9.527435) and after == pytest.approx(9.40214) and final == pytest.approx(9.40214)


def test_as_of_grid_is_recomputed_and_matches_the_stored_one_when_nothing_changed():
    a = load_snapshot("2026-11-27", as_of="2026-11-27")
    b = load_snapshot("2026-11-27")
    for u in b.vols:
        assert np.allclose(a.vols[u], b.vols[u], atol=1e-12)


def test_every_stored_grid_passes_the_static_check():
    """S4: the check ran on every daily grid; M1: those that failed were repaired and the repaired grid passes."""
    c = derived.read("vol_checks")
    assert len(c) > 3700 and c.date.nunique() == 1291
    g = derived.read("vol_grid")
    assert all(grid_ok(np.array(w).reshape(5, -1), tol=REPAIR_TOL) for w in g.W)
    assert c.grid_ok.all()
    assert c.repaired.sum() == g.repaired.sum() > 0                                  # some days did fail and were repaired


def test_stored_surfaces_are_close_to_their_grids():
    """P1: the refit of each tenor row, measured over every stored day, per node in vol; the slices that fell back and the T-jumps are counted."""
    c = derived.read("vol_checks")
    assert c.refit_err.median() < 0.0015 and c.refit_err.quantile(0.99) < 0.012          # measured: median 7.6 vol bp, p99 98 bp, worst 606 bp (13 Apr to 24 Apr 2023)
    assert (c.n_fallback > 0).sum() < 0.02 * len(c) and (c.t_jump >= 0).all()           # measured: 44 days with a fallback slice
    # Audit M3: the tail is bounded, not only the quantile. Measured: worst 322 vol bp, 42 nodes above 100 bp, 35 of them in Apr and May 2023
    # (a known gap: the surface refit misses a cluster of days there; part 4 or V2.10 looks at it). A new cluster elsewhere fails the count.
    assert c.refit_err.max() < 0.035
    bad = c[c.refit_err > 0.01]
    assert len(bad) <= 45 and (bad.date.dt.strftime("%Y-%m").isin(["2023-04", "2023-05"])).sum() <= 36
    assert len(bad[~bad.date.dt.strftime("%Y-%m").isin(["2023-04", "2023-05"])]) <= 8


# ------------------------------------------------------------------ point in time and stale prints (audit M2, L2)
def test_dividend_profile_uses_only_history_up_to_the_day():
    """M2: the profile of day t is the one calibrated on ex-dividend points up to t (and up to as_of), not on the whole file."""
    from randr.forwards.equity import div_profile
    from randr.market.snapshot import _ex_div, profiles
    u = "INDEX.SX5E"
    d = _ex_div("data/canonical")[u]
    t = "2024-03-01"
    got = profiles(t, root="data/canonical")[u]
    h = d[d.index <= t]
    assert np.allclose(got, div_profile(h.index, h.to_numpy()))
    assert not np.allclose(got, div_profile(d.index, d.to_numpy()))                  # the final-history profile differs
    assert np.allclose(profiles(t, as_of="2023-06-30", root="data/canonical")[u], profiles("2023-06-30", root="data/canonical")[u])   # as_of earlier than t
    assert np.allclose(profiles(d.index[0] + __import__("pandas").Timedelta(days=100), root="data/canonical")[u], 1 / 12)        # under a year of history: flat


def test_bond_with_no_print_today_carries_the_last_one_flagged_stale():
    """L2: on 24 Dec 2021 the Swedish market was shut: 5 of 11 bonds printed, all 11 are in the snapshot and the 6 carried ones are flagged."""
    s = load_snapshot("2021-12-24", vols=False)
    assert len(s.bonds) == 11
    stale = {k: v for k, v in s.stale.items() if k.startswith("BOND.")}
    assert len(stale) == 6 and all(v == __import__("pandas").Timestamp("2021-12-23") for v in stale.values())
    assert all(b.terms.maturity > s.date.date() for b in s.bonds)                         # a redeemed bond is not carried
