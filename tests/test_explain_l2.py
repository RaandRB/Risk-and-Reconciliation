"""Truth tests for Level 2 Shapley engine and factored market assembly (E2, E3, E4, E5)."""
from __future__ import annotations

import datetime as dt
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from randr.book import Book, Position, State
from randr.canonical import derived
from randr.curves.bonds import bond_cashflows, dirty
from randr.explain.l1 import decompose_day
from randr.explain.l2 import check_l2_tolerances, decompose_l2_day, prepare_day
from randr.market.market import assemble_market, build_market
from randr.market.snapshot import OIS, load_snapshot
from randr.pricing.bergomi import Bergomi
from randr.pricing.book import value as value_book
from randr.pricing.ctx import PricingContext
from randr.pricing.instruments import T_of
from randr.pricing.slv import STEPS_PER_YEAR


def test_assemble_market_matches_build_market():
    """build_market(snap) and assemble_market produce identical prices at t-1 and t."""
    snap0 = load_snapshot("2025-12-01")
    snap1 = load_snapshot("2025-12-02")
    mk0 = build_market(snap0)
    mk1 = build_market(snap1)
    dm = prepare_day(snap0, snap1)
    book_pos = Position("EQ.OMXS30", "INDEX", "SEK", {"underlying_id": "INDEX.OMXS30"}, ((dt.date(2025, 12, 1), 100.0),))
    opt_pos = Position(
        "OPT.OMX",
        "OPT",
        "SEK",
        {"underlying_id": "INDEX.OMXS30", "strike": 2500.0, "expiry": dt.date(2026, 6, 19), "cp": "C", "multiplier": 100.0},
        ((dt.date(2025, 12, 1), 1.0),),
    )
    bond_pos = Position(
        "BOND.SGB.20280512",
        "BOND",
        "SEK",
        {"coupon": 0.0075, "coupon_freq": 1, "issue_date": dt.date(2017, 5, 12), "maturity_date": dt.date(2028, 5, 12)},
        ((dt.date(2025, 12, 1), 1_000_000.0),),
    )
    bk = Book(dt.date(2025, 12, 1), 0.0, 10_000_000.0, (book_pos, opt_pos, bond_pos))
    st0 = State(snap0.date.date(), cash={"SEK": 0.0, "EUR": 0.0, "USD": 0.0})
    st1 = State(snap1.date.date(), cash={"SEK": 0.0, "EUR": 0.0, "USD": 0.0})
    ctx = PricingContext(paths=512, seed=42)

    m_all0 = dm.market(False, False, False, False, False, False, False)
    m_all1 = dm.market(True, True, True, True, True, True, True)

    v_build0 = value_book(bk, mk0, st0, ctx)["local"].to_numpy()
    v_asm0 = value_book(bk, m_all0, st0, ctx)["local"].to_numpy()
    np.testing.assert_allclose(v_asm0, v_build0, rtol=0, atol=1e-12)

    v_build1 = value_book(bk, mk1, st1, ctx)["local"].to_numpy()
    v_asm1 = value_book(bk, m_all1, st1, ctx)["local"].to_numpy()
    np.testing.assert_allclose(v_asm1, v_build1, rtol=0, atol=1e-12)

    # Also test assemble_market directly with explicit z
    m_direct = assemble_market(snap0, mk0.fits, mk0.z, mk0.surfaces)
    np.testing.assert_allclose(value_book(bk, m_direct, st0, ctx)["local"].to_numpy(), v_build0, rtol=0, atol=1e-12)


def test_bond_rates_and_zspread_orthogonal_under_sticky_tenor():
    """On a 1-day BOND move, Rates and ZSpread separate cleanly without Time=1,ZSpread=0 leaking roll-down into ZSpread."""
    snap0 = load_snapshot("2025-12-01")
    d0 = dt.date(2025, 12, 1)
    d1 = dt.date(2025, 12, 2)
    bond_spec = snap0.bonds[0]
    bond_pos = Position(
        bond_spec.id,
        "BOND",
        bond_spec.terms.ccy,
        {
            "coupon": bond_spec.terms.coupon / 100.0,
            "coupon_freq": bond_spec.terms.freq,
            "issue_date": bond_spec.terms.issue,
            "maturity_date": bond_spec.terms.maturity,
        },
        ((d0, 1_000_000.0),),
    )
    cash_sek = Position("CASH.SEK", "CASH", "SEK", {}, ((d0, 1.0),))
    bk = Book(d0, 0.0, 1_000_000.0, (bond_pos, cash_sek))

    # Case A: Pure Z-spread move (par rates unchanged, bond dirty repriced at z0 + 10 bp on d1)
    mk0 = build_market(snap0)
    z0 = mk0.z[bond_spec.id]
    from randr.curves.fit import fit_ois
    ten, v = snap0.par[OIS[bond_spec.terms.ccy]]
    ois_d1 = fit_ois(list(ten), v, OIS[bond_spec.terms.ccy], d1).curve
    dirty_z_only = dirty(bond_cashflows(bond_spec.terms, d1), ois_d1, z0 + 0.0010)
    snap1_z = replace(
        snap0,
        date=pd.Timestamp(d1),
        bonds=[replace(b, dirty=dirty_z_only) if b.id == bond_spec.id else b for b in snap0.bonds],
    )
    st0 = State(d0, cash={"SEK": 0.0, "EUR": 0.0, "USD": 0.0})
    st1 = State(d1, cash={"SEK": 0.0, "EUR": 0.0, "USD": 0.0})
    l1_z = decompose_day(bk, mk0, st0, build_market(snap1_z), st1)
    l2_z = decompose_l2_day(bk, snap0, st0, snap1_z, st1, l1_z)
    row_z = l2_z[l2_z["id"] == bond_spec.id].iloc[0]
    assert abs(row_z["Rates"]) < 1e-12
    assert row_z["ZSpread"] < -1e-4
    assert abs(row_z["unexplained_bp"]) < 0.05

    # Case B: Pure Rates move (+10 bp par shift, Z-spread unchanged)
    par_bumped = {
        k: (ten_k, val_k + (0.0010 if k == OIS[bond_spec.terms.ccy] else 0.0))
        for k, (ten_k, val_k) in snap0.par.items()
    }
    ten_b, v_b = par_bumped[OIS[bond_spec.terms.ccy]]
    ois_b = fit_ois(list(ten_b), v_b, OIS[bond_spec.terms.ccy], d1).curve
    dirty_r_only = dirty(bond_cashflows(bond_spec.terms, d1), ois_b, z0)
    snap1_r = replace(
        snap0,
        date=pd.Timestamp(d1),
        par=par_bumped,
        bonds=[replace(b, dirty=dirty_r_only) if b.id == bond_spec.id else b for b in snap0.bonds],
    )
    l1_r = decompose_day(bk, mk0, st0, build_market(snap1_r), st1)
    l2_r = decompose_l2_day(bk, snap0, st0, snap1_r, st1, l1_r)
    row_r = l2_r[l2_r["id"] == bond_spec.id].iloc[0]
    assert abs(row_r["ZSpread"]) < 1e-10
    assert row_r["Rates"] < -1e-4
    assert abs(row_r["unexplained_bp"]) < 0.05


def test_barrier_and_volswap_spot_state_and_bergomi_refit_tag(monkeypatch):
    """state.knocked / state.var P&L attribute to Spot (not Time); monthly Bergomi refit lands in unexplained tagged refit."""
    snap0 = load_snapshot("2025-12-01")
    d0 = dt.date(2025, 12, 1)
    d1 = dt.date(2025, 12, 2)
    u = "INDEX.OMXS30"
    s0 = snap0.spots[u]
    # Keep spot numerically identical while changing state.knocked and state.var to isolate path-state attribution cleanly
    snap1 = replace(snap0, date=pd.Timestamp(d1))

    bar_pos = Position(
        "BAR.TEST",
        "BARRIER",
        "SEK",
        {"underlying_id": u, "strike": s0 * 0.95, "barrier": s0 * 0.85, "barrier_type": "down-and-in", "expiry": dt.date(2026, 6, 19), "quantity": 100.0},
        ((d0, 1.0),),
    )
    vs_pos = Position(
        "VS.TEST",
        "VOLSWAP",
        "SEK",
        {"underlying_id": u, "start_date": dt.date(2025, 11, 3), "expiry": dt.date(2026, 6, 19), "strike_vol": 0.18, "vega_notional": 1000.0},
        ((d0, 1.0),),
    )
    cash_sek = Position("CASH.SEK", "CASH", "SEK", {}, ((d0, 1.0),))
    bk = Book(d0, 0.0, 1_000_000.0, (bar_pos, vs_pos, cash_sek))

    b_old = Bergomi(k1=5.0, k2=0.5, theta=0.3, rho12=0.5, nu=0.9, rho_sv=-0.7)
    b_new = Bergomi(k1=5.0, k2=0.5, theta=0.3, rho12=0.5, nu=1.4, rho_sv=-0.5)
    monkeypatch.setattr("randr.explain.l2.load_bergomi", lambda uid, date: b_old if pd.Timestamp(date) <= pd.Timestamp(d0) else b_new)
    monkeypatch.setattr("randr.pricing.slv.load_bergomi", lambda uid, date: b_old if pd.Timestamp(date) <= pd.Timestamp(d0) else b_new)
    monkeypatch.setattr("randr.pricing.bergomi.load_bergomi", lambda uid, date: b_old if pd.Timestamp(date) <= pd.Timestamp(d0) else b_new)

    st0 = State(d0, knocked={"BAR.TEST": False}, var={"VS.TEST": (0.01, 20)}, cash={"SEK": 0.0, "EUR": 0.0, "USD": 0.0})
    st1 = State(d1, knocked={"BAR.TEST": True}, var={"VS.TEST": (0.04, 21)}, cash={"SEK": 0.0, "EUR": 0.0, "USD": 0.0})

    ctx = PricingContext(paths=1024, seed=7)
    mk0 = build_market(snap0)
    mk1 = build_market(snap1)
    l1 = decompose_day(bk, mk0, st0, mk1, st1, ctx=ctx)
    l2 = decompose_l2_day(bk, snap0, st0, snap1, st1, l1, ctx=ctx, mk_prev=mk0, mk_t=mk1)

    r_bar = l2[l2["id"] == "BAR.TEST"].iloc[0]
    assert abs(r_bar["Spot"]) > 1e-5
    assert "refit" in r_bar["tags"]
    assert "knock_in" in r_bar["tags"]

    r_vs = l2[l2["id"] == "VS.TEST"].iloc[0]
    assert r_vs["Spot"] > 1e-4
    assert "refit" in r_vs["tags"]
    assert abs(r_vs["unexplained"]) > 1e-5


def test_steps_pinning_isolates_step_change_from_time():
    """On a ceil(252*T) step-count transition day, steps pinning keeps discretisation jump out of Time and tags step_change."""
    snap0 = load_snapshot("2025-12-01")
    mk0 = build_market(snap0)
    # Find an expiry where ceil(252*T) drops by 1 between 2025-12-01 and 2025-12-02
    exp = dt.date(2026, 6, 19)
    n0 = int(np.ceil(T_of(mk0, exp) * STEPS_PER_YEAR))
    snap1 = replace(snap0, date=pd.Timestamp("2025-12-02"))
    mk1 = build_market(snap1)
    n1 = int(np.ceil(T_of(mk1, exp) * STEPS_PER_YEAR))
    assert n1 < n0

    u = "INDEX.OMXS30"
    vs_pos = Position(
        "VS.STEP",
        "VOLSWAP",
        "SEK",
        {"underlying_id": u, "start_date": dt.date(2025, 11, 3), "expiry": exp, "strike_vol": 0.18, "vega_notional": 1000.0},
        ((dt.date(2025, 12, 1), 1.0),),
    )
    cash_sek = Position("CASH.SEK", "CASH", "SEK", {}, ((dt.date(2025, 12, 1), 1.0),))
    bk = Book(dt.date(2025, 12, 1), 0.0, 1_000_000.0, (vs_pos, cash_sek))
    st0 = State(dt.date(2025, 12, 1), var={"VS.STEP": (0.01, 20)}, cash={"SEK": 0.0, "EUR": 0.0, "USD": 0.0})
    st1 = State(dt.date(2025, 12, 2), var={"VS.STEP": (0.01, 20)}, cash={"SEK": 0.0, "EUR": 0.0, "USD": 0.0})
    b_fixed = Bergomi(k1=5.0, k2=0.5, theta=0.3, rho12=0.5, nu=0.9, rho_sv=-0.7)
    ctx = PricingContext(paths=1024, seed=11, bergomi=b_fixed)

    l1 = decompose_day(bk, mk0, st0, mk1, st1, ctx=ctx)
    l2 = decompose_l2_day(bk, snap0, st0, snap1, st1, l1, ctx=ctx, mk_prev=mk0, mk_t=mk1)
    r = l2[l2["id"] == "VS.STEP"].iloc[0]
    assert "step_change" in r["tags"]

    # Time contribution equals the pinned-step (n0) 1-day theta, NOT the unpinned step-drop jump
    from randr.pricing.book import PRICERS
    v0_pinned = PRICERS["VOLSWAP"](dict(vs_pos.terms, id=vs_pos.id, ccy=vs_pos.ccy), mk0, st0, replace(ctx, steps=n0))
    v1_pinned = PRICERS["VOLSWAP"](dict(vs_pos.terms, id=vs_pos.id, ccy=vs_pos.ccy), mk1, st1, replace(ctx, steps=n0))
    expected_time = (v1_pinned - v0_pinned) / r["nav_prev"]
    np.testing.assert_allclose(r["Time"], expected_time, rtol=0, atol=1e-12)


@pytest.mark.slow
def test_stored_explain_l2_passes_tolerances():
    """Stored explain_l2 parquet covers all explain_l1 rows and passes E5 tolerances."""
    l1 = derived.read("explain_l1")
    l2 = derived.read("explain_l2")
    assert len(l2) == len(l1)
    assert set(l2["date"].unique()) == set(l1["date"].unique())
    check_l2_tolerances(l2)
