"""Part 6 (decisions A4, R7, P2, R3): the revaluation engine. Known input, known answer; the barrier-noise test reads the stored 1 Dec 2025 run."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from randr.book import State, load_book
from randr.market.snapshot import load_snapshot
from randr.pricing import book as pricing_book
from randr.pricing.ctx import PricingContext
from randr.risk import reval

pytestmark = pytest.mark.slow     # reads the stored runs and revalues full scenarios: about 110 s
from randr.scenarios.shock import shock

T0 = "2025-12-01"
CTX = PricingContext()
BP = 1e-4


class Sc:
    """A scenario set given by moves (dicts) on the day's snapshot."""
    def __init__(self, snap, moves, weights=None):
        self.snap, self.moves = snap, moves
        self.weights = np.full(len(moves), 1 / len(moves)) if weights is None else np.asarray(weights)
        self.stress = np.zeros(len(moves), bool)

    def __len__(self):
        return len(self.moves)

    def snapshot(self, i, plain=False):
        return shock(self.snap, self.moves[i])


@pytest.fixture(scope="module")
def snap():
    return load_snapshot(T0)


@pytest.fixture(scope="module")
def book():
    return load_book()


def _stub(book, market, st, ctx):
    """A pricer with no models: every position is worth 1000 SEK per point of SX5E (so the P&L is known from the shock)."""
    return pd.DataFrame(dict(id=[p.id for p in book.positions], sek=[1000.0 * market.snap.spots["INDEX.SX5E"]] * len(book.positions)))


def test_a_run_on_two_scenarios_with_a_stub_pricer_writes_the_table_and_reads_it_back(snap, book, tmp_path):
    moves = [{"spot|INDEX.SX5E": 0.0}, {"spot|INDEX.SX5E": np.log(1.1)}]
    sc = Sc(snap, moves, [0.75, 0.25])
    st = State(snap.date)
    pnl, base = reval.pnl_matrix(book, snap, sc, CTX, st=st, pricer=_stub, workers=2)
    s0 = snap.spots["INDEX.SX5E"]
    assert pnl.shape == (2, len(book.positions))
    assert np.allclose(pnl.iloc[0], 0.0) and np.allclose(pnl.iloc[1], 1000 * s0 * 0.1)
    assert np.allclose(base, 1000 * s0)
    reval.write(pnl, base, sc.weights, sc.stress, T0, 1, root=tmp_path)
    reval.write(pnl, base, sc.weights, sc.stress, T0, 5, root=tmp_path)           # a second horizon beside the first
    reval.write(pnl * 2, base, sc.weights, sc.stress, T0, 1, root=tmp_path)       # rerunning a (day, horizon) replaces its rows
    p2, b2, w2, s2 = reval.read(T0, 1, root=tmp_path)
    assert np.allclose(p2.to_numpy(), (pnl * 2).to_numpy()) and list(p2.columns) == list(pnl.columns)
    assert np.allclose(w2, [0.75, 0.25]) and not s2.any() and np.allclose(b2, base)
    assert np.allclose(reval.read(T0, 5, root=tmp_path)[0].to_numpy(), pnl.to_numpy())


def test_the_zero_shock_row_is_zero_and_the_same_scenario_twice_gives_the_same_pnl(snap, book):
    up = {"spot|INDEX.SX5E": -0.05, "par|SEK.OIS.SWESTR|5Y": 10.0, "fx|FX.EURSEK": 0.02}
    sc = Sc(snap, [{}, up, up])
    pnl, base = reval.pnl_matrix(book, snap, sc, CTX, workers=3)
    assert (pnl.iloc[0] == 0.0).all()                                           # every position, the barrier and the basket included
    assert (pnl.iloc[1] == pnl.iloc[2]).all()                                   # common random numbers
    assert (pnl.iloc[1].abs() > 0).sum() >= 8                                   # the shock moves most positions (the test is not vacuous)
    assert abs(base.sum() - pricing_book.nav(book, reval.build_market(snap), reval.book_state(book, snap.date), CTX)) < 1e-6


def test_a_bonds_pnl_on_a_small_parallel_shock_matches_minus_dv01_times_the_move_to_second_order(snap, book):
    bond = "BOND.SGB.20280512"
    cur = "SEK.OIS.SWESTR"
    ten = list(snap.par[cur][0])
    par = lambda d: {f"par|{cur}|{t}": d for t in ten}
    sc = Sc(snap, [par(d) for d in (1.0, -1.0, 5.0, -5.0)])
    pnl, base = reval.pnl_matrix(book, snap, sc, CTX, workers=4, only=(bond,))
    up1, dn1, up5, dn5 = pnl[bond]
    dv01 = (dn1 - up1) / 2                                                     # SEK per bp: positive, a bond loses when rates rise
    conv = up1 + dn1                                                           # the second-order term, per bp squared (twice the half)
    assert dv01 > 0 and abs(up1 + dv01) < 0.01 * dv01                          # first order at 1 bp
    for d, v in ((5.0, up5), (-5.0, dn5)):
        assert abs(v - (-dv01 * d + 0.5 * conv * d * d)) < 2e-3 * dv01 * abs(d)  # second order at 5 bp: what is left is the third-order term
    assert abs(up5 + dv01 * 5) > 5 * abs(conv)                                 # and the convexity is not nothing: first order alone is worse


def test_the_barriers_scenario_pnl_standard_error_is_below_two_percent_of_its_es_contribution():
    pnl, base, w, stress = reval.read(T0, 1)
    book, snap = load_book(), load_snapshot(T0)
    bar = book.of_type("BARRIER")[0].id
    tot = pnl.sum(axis=1).to_numpy()
    o = np.argsort(tot)
    cw = np.cumsum(w[o])
    k = int(np.searchsorted(cw, 0.025)) + 1                                    # the scenarios of the 97.5% tail
    tail = o[:k]
    wt = np.minimum(w[tail], 0.025 - (cw[:k] - w[tail]))
    contrib = (wt * pnl[bar].to_numpy()[tail]).sum() / 0.025
    from randr.scenarios.shock import Scenarios
    sc = Scenarios(snap, 1)
    nz = reval.barrier_noise(book, snap, sc, list(tail), CTX)                  # every scenario of the tail
    se = (nz.pnl_a - nz.pnl_b).abs() / np.sqrt(2)                              # SE of one scenario's P&L from two independent seeds
    se_all = np.sqrt((((wt / 0.025) * se.to_numpy()) ** 2).sum())            # the tail mean's SE: independent scenario noises, each weighted
    print(f"barrier ES97.5 contribution {contrib:,.0f} SEK, SE {se_all:,.0f} ({abs(se_all / contrib):.2%}); flip rate {nz.flip.mean():.3%}, knocked {nz.knocked.mean():.2%}")
    assert abs(se_all) < 0.02 * abs(contrib)


def test_no_stored_scenario_values_the_barrier_above_the_vanilla_put_it_is_a_part_of():
    """A down-and-in put is worth at most the put (audit H1: a stray wing on 12 Nov 2025 once made it worth six times as much). The eight scenarios
    with the barrier's largest stored P&L, repriced on their own surface, against Black's put at the surface's vol at the strike (10% for the Monte Carlo)."""
    from randr.book import state as book_state
    from randr.market.market import build_market
    from randr.pricing.black import black
    from randr.pricing.instruments import T_of, df1, iv1
    from randr.scenarios.shock import Scenarios
    pnl, base, w, stress = reval.read(T0, 1)
    book, snap = load_book(), load_snapshot(T0)
    p = book.of_type("BARRIER")[0]
    terms = dict(p.terms, id=p.id, ccy=p.ccy)
    sc = Scenarios(snap, 1)
    st = book_state(book, snap.date)
    for i in np.argsort(-pnl[p.id].to_numpy())[:8]:
        mk = build_market(sc.snapshot(int(i)))
        T = T_of(mk, terms["expiry"])
        F = float(mk.index_fwd(terms["underlying_id"], [T])[0])
        put = terms["quantity"] * float(black(F, terms["strike"], iv1(mk.surfaces[terms["underlying_id"]], terms["strike"], T), T, df1(mk.ois(terms["ccy"]), T), "P"))
        v = pricing_book.PRICERS["BARRIER"](terms, mk, st, CTX)
        assert v <= 1.10 * put, f"scenario {i}: barrier {v:,.0f} above the put {put:,.0f}"
