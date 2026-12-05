"""Part 7 (decisions R2, R3, R8, R11, S2): measures, Euler contributions, sensitivities, the Taylor VaR and the residual add-on. Known input, known answer."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from randr.book import load_book
from randr.market.market import build_market
from randr.market.snapshot import load_snapshot
from randr.pricing import instruments as ins
from randr.pricing.ctx import PricingContext
from randr.risk import addon, contrib, reval, sensitivities as sens, taylor
from randr.risk.measures import bootstrap_rel_se, headline, jitter, tail_weights, var_es
from randr.scenarios.shock import shock
from randr.surfaces.grid import GT

T0 = "2025-12-01"
CTX = PricingContext()


@pytest.fixture(scope="module")
def snap():
    return load_snapshot(T0)


@pytest.fixture(scope="module")
def book():
    return load_book()


# ------------------------------------------------------------------ measures and contributions
def test_var_es_equal_weights():
    pnl = np.arange(1, 1001, dtype=float) - 500.5     # -499.5 .. 499.5
    var, es = var_es(pnl, np.full(1000, 1e-3), a=0.01)
    assert 489.5 <= var <= 490.5                      # 10th or 11th worst, depending on float rounding at exactly 1%
    assert np.isclose(es, np.mean(np.arange(490.5, 500.0, 1.0)))   # mean of the 10 worst

def test_weighted_es_and_var_on_a_hand_vector():
    pnl, w = np.array([-10.0, -5.0, -2.0, 0.0, 3.0]), np.array([0.01, 0.02, 0.02, 0.45, 0.5])
    var, es = var_es(pnl, w, 0.025)
    assert var == 5.0                                                     # the weight reaches 2.5% inside the second scenario
    assert es == pytest.approx((10 * 0.01 + 5 * 0.015) / 0.025, abs=1e-12)    # the straddling scenario counts for 0.015 of its 0.02
    assert tail_weights(pnl, w, 0.025).tolist() == pytest.approx([0.01, 0.015, 0, 0, 0])
    h = headline(pnl, w)
    assert h["es975"] == es and h["var99"] == 10.0 and h["ratio"] == pytest.approx(es / h["es99"])


def test_euler_contributions_sum_to_es_and_group_back(book):
    rng = np.random.default_rng(1)
    ids = [p.id for p in book.positions]
    pnl = pd.DataFrame(rng.standard_t(4, (1246, len(ids))) * 1e5, columns=ids)
    w = rng.random(1246)
    w /= w.sum()
    c = contrib.euler(pnl, w)
    assert c.sum() == pytest.approx(var_es(pnl.sum(axis=1).to_numpy(), w, 0.025)[1], rel=1e-10)
    g = contrib.grouped(c, book)
    for key in ("type", "ccy"):
        assert contrib.by(g, key).sum() == pytest.approx(c.sum(), rel=1e-12)
    assert set(contrib.by(g, "ccy").index) <= {"SEK", "EUR", "USD"}


def test_es975_is_steadier_than_es99_in_a_sample_and_jitter_on_a_hand_series():
    x = np.random.default_rng(2).standard_t(5, 1250) * 1e5
    se = bootstrap_rel_se(x, np.full(1250, 1 / 1250), n=200, seed=1)
    assert se["es975"] < se["es99"]                                          # averaging more scenarios is the point of R3; against VaR99 it is no rule (the stored book: VaR99 3.7% against ES97.5 4.5% at 1 day)
    assert jitter([100.0, 110.0, 99.0]) == pytest.approx(0.1)


# ------------------------------------------------------------------ the residual add-on
def test_residual_pnl_sums_the_blocks_residual_days_times_the_node_sensitivities():
    idx = pd.date_range("2025-01-01", periods=5, freq="B")
    R = pd.DataFrame([[1.0, 0.0], [0.0, 2.0], [3.0, 3.0], [0.5, 0.5], [1.0, 1.0]], index=idx)
    g = {"U": np.array([10.0, 100.0])}
    one = addon.residual_pnl(g, {"U": R}, idx[[0, 2]], 1)
    assert one.tolist() == [10.0, 330.0]
    two = addon.residual_pnl(g, {"U": R}, idx[[0, 3]], 2)                   # block 0: days 0 and 1; block 1: days 3 and 4
    assert two.tolist() == [10.0 + 200.0, 5.0 + 50.0 + 10.0 + 100.0]
    a = addon.addon(g, {"U": R}, idx, 1, np.full(5, 0.2), a=0.4)           # the worst 40% of {10, 200, 330, 55, 110} is {10, 55}
    assert a == pytest.approx(-(0.2 * 10 + 0.2 * 55) / 0.4)


# ------------------------------------------------------------------ sensitivities through the real bump path
SEK_CURVE = "SEK.OIS.SWESTR"


def test_key_rate_dv01s_sum_to_the_parallel_dv01(snap, book):
    sub = replace(book, positions=tuple(p for p in book.positions if p.id in ("BOND.SGB.20280512", "IRS.SEK.0001")))
    ten = list(snap.par[SEK_CURVE][0])
    fs = [f"par|{SEK_CURVE}|{t}" for t in ten]
    kw = dict(ctx=CTX, groups={"par|parallel": {f: 1.0 for f in fs}}, workers=4)
    s = sens.factor_sens(sub, snap, fs, size={"par": 0.01}, **kw)
    krs, par = sum(s.loc[(f, "BOND.SGB.20280512"), "delta"] for f in fs), s.loc[("par|parallel", "BOND.SGB.20280512"), "delta"]
    assert par < 0 and krs == pytest.approx(par, rel=1e-5)                              # a long bond loses when rates rise; 3e-7 measured
    assert abs(s.loc[("par|parallel", "IRS.SEK.0001"), "delta"]) < 1e-6 * abs(par)      # a swap at par: a shift of the OIS curve leaves it at par (the IBOR quotes stay)


def test_bump_delta_of_a_put_equals_the_black_scholes_delta_on_a_flat_surface(snap, book):
    u = "INDEX.SX5E"
    W = np.tile((0.2 ** 2 * GT)[:, None], (1, 25))
    sn = replace(snap, vols={**snap.vols, u: W})
    p = book.get("OPT.OESX.20270618.P.2300")
    sub = replace(book, positions=(p,))
    s = sens.factor_sens(sub, sn, [f"spot|{u}"], ctx=CTX, workers=1)
    mk = build_market(sn)
    terms = dict(p.terms, id=p.id, ccy=p.ccy)
    T = ins.T_of(mk, terms["expiry"])
    F, K = float(mk.index_fwd(u, [T])[0]), terms["strike"]
    d1 = (np.log(F / K) + 0.5 * 0.2 ** 2 * T) / (0.2 * np.sqrt(T))
    spot = sn.spots[u]
    dP = ins.df1(mk.ois("EUR"), T) / np.exp(-0.0) * (norm.cdf(d1) - 1) / ins.df1(mk.ois("EUR"), T)   # dF/dS = 1/P and the discount is P: delta = N(d1) - 1
    eur_sek = sn.fx["FX.EURSEK"]
    analytic = p.qty(sn.date) * terms["multiplier"] * dP * spot * eur_sek                            # SEK per unit of log spot
    assert s.loc[(f"spot|{u}", p.id), "delta"] == pytest.approx(analytic, rel=1e-3)


def test_one_node_bump_gives_a_positive_vega_to_a_long_put_and_less_than_the_whole_surface(snap, book):
    u = "INDEX.SX5E"
    W = np.tile((0.2 ** 2 * GT)[:, None], (1, 25))
    sn = replace(snap, vols={**snap.vols, u: W})
    p = book.get("OPT.OESX.20270618.P.2300")
    sub = replace(book, positions=(p,))
    nv = sens.node_vega(sub, sn, ctx=CTX, workers=1, uids=[u], nodes={(3, 12), (4, 12)})
    assert (nv.vega > 0).all() and nv.vega.sum() < 0.5 * abs(p.qty(sn.date)) * 10 * 5e3 * sn.fx["FX.EURSEK"]   # a loose ceiling: whole-surface vega per vol point
    b = sens.buckets(nv.assign(tenor=nv.tenor))
    assert b.loc[GT[3], "atm"] == pytest.approx(nv[nv.tenor == 3].vega.sum())


# ------------------------------------------------------------------ the Taylor VaR on a linear book
class _Sc:
    def __init__(self, snap, factors, moves, w):
        self.snap, self.factors, self.moves, self.weights = snap, factors, moves, w
        self.stress = np.zeros(len(w), bool)

    def __len__(self):
        return len(self.weights)

    def snapshot(self, i, plain=False):
        return shock(self.snap, dict(zip(self.factors, self.moves[i])))


def _linear(book, market, st, ctx):
    """Every position worth 2e6 SEK per percentage point of the sum of the SEK par quotes (so exactly linear in the shock in bp)."""
    v = 2e6 * 100 * float(np.sum(market.snap.par[SEK_CURVE][1]))
    return pd.DataFrame(dict(id=[p.id for p in book.positions], sek=[v] * len(book.positions)))


def test_delta_gamma_var_equals_full_revaluation_for_a_linear_book(snap, book):
    ten = list(snap.par[SEK_CURVE][0])[:4]
    fs = [f"par|{SEK_CURVE}|{t}" for t in ten]
    rng = np.random.default_rng(3)
    moves = rng.normal(0, 4.0, (60, len(fs)))
    w = rng.random(60)
    w /= w.sum()
    sub = replace(book, positions=book.positions[:3])
    sc = _Sc(snap, fs, moves, w)
    full, base = reval.pnl_matrix(sub, snap, sc, CTX, pricer=_linear, workers=2)
    s = sens.factor_sens(sub, snap, fs, ctx=CTX, pricer=_linear, workers=2)
    approx = taylor.taylor_pnl(s, moves, fs, list(full.columns))
    assert np.allclose(approx.to_numpy(), full.to_numpy(), rtol=1e-6, atol=1e-3)
    assert s.gamma.abs().max() < 1e-3 * s.delta.abs().max()                                       # linear: no gamma
    for a in (0.01, 0.025):
        assert var_es(approx.sum(axis=1).to_numpy(), w, a) == pytest.approx(var_es(full.sum(axis=1).to_numpy(), w, a), rel=1e-6)


def test_basket_correlation_sensitivity_is_the_central_difference_of_the_correlation_bump(snap, book):
    def stub(b, mk, st, ctx):                                    # value 5000 c + 300 c^2 in the bump c: delta 5000, no bias from the quadratic term
        return pd.DataFrame(dict(id=[p.id for p in b.positions], sek=[5000 * ctx.corr_bump + 300 * ctx.corr_bump ** 2 + 7.0 for _ in b.positions]))
    d = sens.corr_sens(book, snap, pricer=stub, h=0.02)
    assert list(d.index) == [p.id for p in book.positions if p.type == "BASKET"]
    assert d.iloc[0] == pytest.approx(5000.0, rel=1e-12)


def test_the_real_baskets_correlation_delta_matches_a_wider_bump(snap, book):
    d1, d2 = (sens.corr_sens(book, snap, ctx=CTX, h=h).iloc[0] for h in (0.01, 0.05))
    assert d1 != 0 and d2 == pytest.approx(d1, rel=0.2)


def test_a_scenario_day_the_index_has_no_grid_adds_no_residual_and_none_is_counted_twice():
    idx = pd.DatetimeIndex(["2025-01-01", "2025-01-02", "2025-01-04", "2025-01-05"])          # the index has no grid on the 3rd
    R = pd.DataFrame([[1.0], [2.0], [4.0], [8.0]], index=idx)
    cal = pd.date_range("2025-01-01", periods=5)
    starts = cal[[0, 1, 2, 3]]
    one = addon.residual_pnl({"U": np.array([1.0])}, {"U": R}, starts, 1, ends=starts)
    assert one.tolist() == [1.0, 2.0, 0.0, 4.0]                    # the 3rd (no row) is 0, not the next day's 4 again
    two = addon.residual_pnl({"U": np.array([1.0])}, {"U": R}, starts[:3], 2, ends=cal[[1, 2, 3]])
    assert two.tolist() == [3.0, 2.0, 4.0]                         # blocks 1-2, 2-3, 3-4 January: each row once per block


def test_plain_moves_are_the_blocks_raw_sums():
    from types import SimpleNamespace
    from randr.scenarios.shock import Scenarios
    sc = SimpleNamespace(_dx=np.array([[1.0, 10.0], [2.0, 20.0], [4.0, 40.0], [8.0, 80.0]]), starts=np.array([0, 1, 2]), horizon=2)
    assert Scenarios.plain_moves(sc).tolist() == [[3.0, 30.0], [6.0, 60.0], [12.0, 120.0]]
