"""Part 3 pricers (decision B7): known input, known answer. The market tests use the stored 1 Dec 2025 snapshot; the model tests a stub market."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from randr.book import load_book, state
from randr.market.market import build_market
from randr.market.snapshot import load_snapshot
from randr.pricing import basket as bk
from randr.pricing import book as pb
from randr.pricing import instruments as ins
from randr.pricing import varswap as vs
from randr.pricing.black import black
from randr.pricing.closed import BGK, down_in_put_daily, rr_down_in_put, volswap_fair
from randr.pricing.ctx import PricingContext
from randr.surfaces.grid import GT
from randr.surfaces.surface import Surface

D0 = dt.date(2025, 12, 1)


class Flat:
    def __init__(self, r):
        self.r = r

    def df(self, t):
        return np.exp(-self.r * np.asarray(t, float))


class Stub:
    """A market with one flat-vol index, a flat curve and no dividends: enough for the model pricers."""
    def __init__(self, sigma=0.2, r=0.03, S=100.0, date=D0, ids=("INDEX.SX5E",), fx=1.0):
        self.date = pd.Timestamp(date)
        self.r, self.S, self.fxr = r, S, fx
        W = np.tile((sigma ** 2 * GT)[:, None], (1, 25))
        self.surfaces = {u: Surface.from_grid(W, lambda T: S * np.exp(r * np.asarray(T, float))) for u in ids}
        self.snap = type("S", (), {"spots": {u: S for u in ids}})()

    def ois(self, ccy):
        return Flat(self.r)

    def index_fwd(self, u, T):
        return self.S * np.exp(self.r * np.asarray(T, float))

    def fx_fwd(self, pair, T):
        return np.full(len(T), self.fxr)


# ------------------------------------------------------------------ IRS and bond on the real market
@pytest.fixture(scope="module")
def mkt():
    return build_market(load_snapshot(D0))


def test_irs_at_par_is_worth_zero_and_a_bond_prices_to_its_dirty_price(mkt):
    book = load_book()
    st = state(book, D0)
    p = book.get("IRS.SEK.0001")
    terms = dict(p.terms, id=p.id, ccy=p.ccy)
    assert abs(ins.irs(terms, mkt, st, None)) < 1e-6 * terms["notional"]                       # booked at its par rate
    moved = dict(terms, fixed_rate=terms["fixed_rate"] - 0.001)
    assert ins.irs(moved, mkt, st, None) > 0.0 and ins.irs(dict(moved, pay_fixed=False), mkt, st, None) < 0.0    # pay fixed gains when the rate was lower
    for b in mkt.snap.bonds:
        if b.id in ("BOND.SGB.20280512", "BOND.DBR.20320815"):
            bt = book.get(b.id).terms
            assert ins.bond(dict(bt, id=b.id, ccy=book.get(b.id).ccy), mkt, st, None) == pytest.approx(b.dirty, abs=1e-8)


# ------------------------------------------------------------------ Black-Scholes
def test_black_put_hand_value_and_put_call_parity():
    S, K, sig, T, r = 100.0, 100.0, 0.2, 1.0, 0.05
    F, df = S * np.exp(r * T), np.exp(-r * T)
    put, call = black(F, K, sig, T, df, "P"), black(F, K, sig, T, df, "C")
    assert call == pytest.approx(10.450583572185565, abs=1e-9) and put == pytest.approx(5.573526022256971, abs=1e-9)      # textbook: C 10.4506, P 5.5735
    assert call - put == pytest.approx(S - K * df, abs=1e-10)


# ------------------------------------------------------------------ variance swap by replication
def test_variance_swap_on_a_flat_surface_is_sigma_squared():
    sig = 0.25
    m = Stub(sigma=sig)
    for T in (0.5, 1.0, 2.0):
        k, share = vs.replicate(m.surfaces["INDEX.SX5E"], 100.0 * np.exp(0.03 * T), T)
        assert k == pytest.approx(sig ** 2, rel=5e-3)           # surface interpolation in the wings and the strike cut at F/6, 6F: well under a vol point
        assert 0 < share < 0.3


def test_variance_swap_fair_strike_blends_realised_and_replicated():
    sig, rv = 0.25, 0.09
    m = Stub(sigma=sig)
    cal_days = 252
    terms = dict(id="V", ccy="EUR", underlying_id="INDEX.SX5E", start_date=D0 - dt.timedelta(days=200), expiry=D0 + dt.timedelta(days=300), annualisation=252,
                 vega_notional=20000.0, strike_vol=0.25)
    N = vs._count(__import__("randr.conventions.calendar", fromlist=["calendar"]).calendar("TARGET"), terms["start_date"], terms["expiry"])
    n = 120
    state_ = type("St", (), {"var": {"V": (rv * n / 252, n)}})()
    kf, krep, _, w = vs.fair_variance(terms, m, state_, None)
    assert w == pytest.approx(n / N) and krep == pytest.approx(sig ** 2, rel=5e-3)
    assert kf == pytest.approx(w * rv + (1 - w) * krep, rel=1e-12)
    v = vs.variance_swap(terms, m, state_, None)
    assert v == pytest.approx(20000 / (2 * 25) * 1e4 * (kf - 0.0625) * np.exp(-0.03 * (terms["expiry"] - D0).days / 365.0), rel=1e-3)


def test_volswap_convexity_vanishes_with_the_vol_of_vol():
    assert volswap_fair(0.04, 1.0, 0.0) == pytest.approx(0.2) and volswap_fair(0.04, 1.0, 0.1) < 0.2
    assert volswap_fair(0.04, 0.0, 0.5) == pytest.approx(0.2)                              # nothing left to come


# ------------------------------------------------------------------ basket
def _basket_terms(ids, w, T=1.0, S=100.0):
    return dict(underlying_ids=list(ids), weights=list(w), initial_levels=[S] * len(ids), strike=1.0, cp="C", expiry=D0 + dt.timedelta(days=365), notional=1.0)


def test_one_asset_basket_equals_black_scholes_within_three_standard_errors():
    m = Stub(sigma=0.2, r=0.03)
    st = type("St", (), {"fx0": {"SEK": 1.0, "EUR": 1.0, "USD": 1.0}})()
    t = _basket_terms(["INDEX.OMXS30"], [1.0])
    m.surfaces["INDEX.OMXS30"] = m.surfaces["INDEX.SX5E"]
    r = bk.price(t, m, st, PricingContext(paths=2 ** 14), corr=np.eye(1))
    ref = float(black(np.exp(0.03), 1.0, 0.2, 1.0, np.exp(-0.03), "C"))
    assert abs(r.value - ref) < 3 * r.se + 1e-12 and r.se < 0.05


def test_geometric_control_variate_closed_form_matches_plain_mc():
    ids = ["INDEX.SX5E", "INDEX.SPX", "INDEX.OMXS30"]
    m = Stub(sigma=0.2, r=0.03, ids=ids)
    st = type("St", (), {"fx0": {"SEK": 1.0, "EUR": 1.0, "USD": 1.0}})()
    C = np.array([[1, .6, .7], [.6, 1, .5], [.7, .5, 1.0]])
    r = bk.price(_basket_terms(ids, [1 / 3] * 3), m, st, PricingContext(paths=2 ** 16), corr=C)
    assert r.geo_mc == pytest.approx(r.geo_exact, rel=5e-3)
    assert r.plain == pytest.approx(r.value, rel=1e-2) and r.se < 0.5 * r.plain / 100        # the control variate is there to shrink the error
    r2 = bk.price(_basket_terms(ids, [1 / 3] * 3), m, st, PricingContext(paths=2 ** 16), corr=C)
    assert r2.value == r.value                                                              # same seed, same numbers


# ------------------------------------------------------------------ Reiner-Rubinstein with the BGK shift
def _mc_down_in_put(S, K, H, sig, T, r, q, n=100_000, steps=None, seed=1):
    steps = steps or int(round(T * 252))
    rng = np.random.default_rng(seed)
    dt_ = T / steps
    z = rng.standard_normal((n, steps))
    path = S * np.exp(np.cumsum((r - q - 0.5 * sig ** 2) * dt_ + sig * np.sqrt(dt_) * z, axis=1))
    hit = (path <= H).any(axis=1)
    pay = np.maximum(K - path[:, -1], 0.0) * hit * np.exp(-r * T)
    return pay.mean(), pay.std() / np.sqrt(n)


def test_reiner_rubinstein_bgk_matches_the_daily_monitored_value():
    S, K, H, sig, T, r, q = 100.0, 100.0, 75.0, 0.2, 2.0, 0.03, 0.02
    mc, se = _mc_down_in_put(S, K, H, sig, T, r, q)
    assert down_in_put_daily(S, K, H, sig, T, r, q) == pytest.approx(mc, abs=3 * se + 0.02)
    cont = rr_down_in_put(S, K, H, sig, T, r, q)
    assert cont > down_in_put_daily(S, K, H, sig, T, r, q) > 0                          # daily monitoring misses crossings: cheaper than continuous
    assert down_in_put_daily(S, K, 1e-6 * H, sig, T, r, q) == pytest.approx(0.0, abs=1e-9)
    assert BGK == pytest.approx(0.5826, abs=1e-4)
    # at or below the barrier: a vanilla put
    d1 = (np.log(70 / K) + (r - q + 0.5 * sig ** 2) * T) / (sig * np.sqrt(T))
    van = K * np.exp(-r * T) * norm.cdf(-(d1 - sig * np.sqrt(T))) - 70 * np.exp(-q * T) * norm.cdf(-d1)
    assert down_in_put_daily(70.0, K, H, sig, T, r, q) == pytest.approx(van, abs=1e-10)


# ------------------------------------------------------------------ book, state, NAV
def test_scripted_trades_change_holdings_on_their_dates():
    b = load_book()
    om, i2 = b.get("EQ.OMXS30"), b.get("IRS.SEK.0002")
    assert om.qty("2026-06-30") == pytest.approx(2 * om.qty("2026-07-01"))               # half sold on 1 Jul 2026
    assert i2.qty("2026-03-01") == 0 and i2.qty("2026-03-02") == 1                      # the IRS is raised on 2 Mar 2026
    assert b.get("IRS.SEK.0001").qty(D0) == 1
    o = b.get("OPT.OESX.20260619.P.2300")
    assert state(b, "2026-06-22").cash != state(b, "2026-06-15").cash                   # the June 2026 option settled into cash


def test_realised_variance_in_state_equals_a_hand_computation():
    from randr.canonical import market as canon
    b = load_book()
    t = "2026-03-02"
    c = canon.load("data/canonical", "index_eod", start="2025-11-20", end=t)
    c = c[c.instrument_id == "INDEX.SX5E"].sort_values("date").set_index("date").close
    c = c.loc["2025-12-01":t]
    r = [np.log(c.iloc[i] / c.iloc[i - 1]) for i in range(1, len(c))]
    sq, n = state(b, t).var["VARSWAP.SX5E.0001"]
    assert n == len(r) and sq == pytest.approx(sum(x * x for x in r), rel=1e-12)


def test_nav_on_day_one_is_100_msek(mkt):
    b = load_book()
    v = pb.value(b, mkt, state(b, D0))
    has = v.bench_local.notna() & (v.bench_local != 0) | v.type.isin(["BARRIER", "VOLSWAP"])
    closed = v.sek.sum() - (v.sek - v.bench_local.fillna(0) * v.fx)[has].sum()           # the book with the closed-form barrier and vol swap: its inception NAV
    assert closed == pytest.approx(100e6, abs=2e3)          # 1.1k SEK short since the edge-secant wing extrapolation (audit H1) moved the surface at a strike; the book was sized before it
    assert abs(v.sek.sum() / 100e6 - 1) < 0.005          # part 4's SLV barrier (skew) adds the reserve over the closed form: 0.27 percent of NAV on day 1
    assert v.nav_share.sum() == pytest.approx(1.0) and set(v.id) == {p.id for p in b.positions}
    assert abs(v.set_index("id").sek["VARSWAP.SX5E.0001"]) < 1e3 and abs(v.set_index("id").sek["IRS.SEK.0001"]) < 1.0      # struck at fair value; the variance swap is 583 SEK off since the edge-secant wing extrapolation (audit H1) changed the replicating wings, the book being struck before it
