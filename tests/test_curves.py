"""Truth tests for curves (C1 to C5): the fit reprices its quotes, recovers the generator's curve, and its Jacobian
gives the same par DV01 as refitting; monotone convex keeps positive forwards; bonds reprice at their Z-spread.

Tolerances (pinned here, stated in workbench/builds/2026-12-01-stage2-risk.md):
  REPRICE   0.01 bp   every par quote, from the brief
  PILLAR    0.1 bp    fitted OIS zero minus the generator's true zero at each pillar from 3M, from the brief
  FRONT     0.5 bp    the same at 1W and 1M: no quote fixes the curve over the two days to spot, so the stub is
                      interpolated (a deviation from the brief, accepted 2026-12-01, to check in V2.13)
  DV01_REL  1e-6      Jacobian par DV01 against bump-and-refit, from the brief
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from randr.conventions.instruments import SWAPS, BondTerms, swap_legs, swap_par
from randr.curves.bonds import bond_cashflows, dirty, zspread
from randr.curves.curve import Curve
from randr.curves.fit import fit_ois, fit_proj
from randr.curves.interp import LogLinearDF, MonotoneConvex

REPRICE, PILLAR, FRONT, DV01_REL = 1e-6, 1e-5, 5e-5, 1e-6
ASOF = dt.date(2026, 11, 27)
OIS_TENORS = ["1W", "1M", "3M", "6M", "9M", "1Y", "18M", "2Y", "3Y", "4Y", "5Y", "7Y", "10Y", "12Y", "15Y", "20Y", "30Y"]
IRS_TENORS = OIS_TENORS[5:]
CQ_FILE = Path(__file__).resolve().parents[1] / "data" / "canonical" / "market" / "curve_quotes.parquet"


def ns(t, b0=0.03, b1=-0.012, b2=0.015, lam=1.8):
    t = np.maximum(np.asarray(t, float), 1e-9)
    x = t / lam
    f = (1 - np.exp(-x)) / x
    return b0 + b1 * f + b2 * (f - np.exp(-x))


class NS:
    def __init__(self, **kw):
        self.kw = kw

    def df(self, t):
        t = np.asarray(t, float)
        return np.exp(-ns(t, **self.kw) * t)


# ------------------------------------------------------------------ interpolation
def test_monotone_convex_positive_forwards_and_loglinear_pillar_dfs():
    rng = np.random.default_rng(7)
    for _ in range(200):
        t = np.sort(rng.uniform(0.02, 30, 12))
        f = rng.uniform(0.0005, 0.08, 12)                     # positive discrete forwards, rough on purpose
        y = np.cumsum(f * np.diff(np.r_[0, t]))
        z = y / t
        mc, ll = MonotoneConvex(t, z), LogLinearDF(t, z)
        x = np.linspace(0, 35, 4001)
        assert mc.fwd(x).min() >= 0
        assert np.abs(mc.y(t) - ll.y(t)).max() < 1e-14
        # the forward is the derivative of y = z t (central difference; error below 1e-7 for these curvatures)
        h = 1e-6
        assert np.abs((mc.y(x[1:] + h) - mc.y(x[1:] - h)) / (2 * h) - mc.fwd(x[1:])).max() < 1e-6


def test_monotone_convex_reproduces_a_linear_forward():
    # Hagan-West: a straight-line forward curve is reproduced exactly between interior pillars
    t = np.arange(1.0, 11.0)
    fwd = lambda s: 0.01 + 0.002 * s
    z = (0.01 * t + 0.001 * t**2) / t
    mc = MonotoneConvex(t, z)
    x = np.linspace(2.0, 9.0, 71)
    assert np.abs(mc.fwd(x) - fwd(x)).max() < 1e-12


# ------------------------------------------------------------------ fit on a known curve
def _pillars_close(curve, z_true):
    err = np.abs(curve.z - z_true)
    front = curve.t < 0.2                                      # 1W and 1M pillars
    assert err[front].max() < FRONT and err[~front].max() < PILLAR, err


def _quotes(truth, curve_id, tenors, proj=None):
    return np.array([swap_par(swap_legs(ASOF, t, SWAPS[curve_id]), truth, proj) for t in tenors])


def test_ois_fit_reprices_and_recovers_known_curve():
    truth = NS()
    q = _quotes(truth, "EUR.OIS.ESTR", OIS_TENORS)
    fit = fit_ois(OIS_TENORS, q, "EUR.OIS.ESTR", ASOF)
    assert np.abs(fit.resid).max() < REPRICE
    zt = -np.log(truth.df(fit.curve.t)) / fit.curve.t
    _pillars_close(fit.curve, zt)


def test_projection_fit_reprices():
    disc, proj = NS(), NS(b0=0.033)
    q = _quotes(disc, "SEK.IRS.STIBOR3M", IRS_TENORS, proj)
    d = fit_ois(OIS_TENORS, _quotes(disc, "SEK.OIS.SWESTR", OIS_TENORS), "SEK.OIS.SWESTR", ASOF).curve
    fit = fit_proj(IRS_TENORS, q, "SEK.IRS.STIBOR3M", d, ASOF)
    assert np.abs(fit.resid).max() < REPRICE


def test_par_dv01_jacobian_equals_bump_and_refit():
    q = _quotes(NS(), "EUR.OIS.ESTR", OIS_TENORS)
    fit = fit_ois(OIS_TENORS, q, "EUR.OIS.ESTR", ASOF)
    x = np.array([0.7, 2.6, 6.3, 13.0, 25.0])                  # value: a strip of zero-coupon bonds between pillars
    value = lambda c: float(c.df(x).sum())
    h = 1e-7

    def d5(f):                                                 # five-point central difference, error O(h^4)
        return (8 * (f(h) - f(-h)) - (f(2 * h) - f(-2 * h))) / (12 * h)

    dv_dz = np.array([d5(lambda s: value(Curve(fit.curve.t, fit.curve.z + s * e))) for e in np.eye(len(q))])
    jac = fit.par_sens(dv_dz)
    for j in (2, 7, 10, 13, 16):
        e = np.eye(len(q))[j]
        refit = d5(lambda s: value(fit_ois(OIS_TENORS, q + s * e, "EUR.OIS.ESTR", ASOF).curve))
        assert jac[j] == pytest.approx(refit, rel=DV01_REL)


# ------------------------------------------------------------------ bonds
def test_bond_reprices_its_dirty_price_at_its_zspread():
    c = fit_ois(OIS_TENORS, _quotes(NS(), "EUR.OIS.ESTR", OIS_TENORS), "EUR.OIS.ESTR", ASOF).curve
    f = bond_cashflows(BondTerms(1.7, dt.date(2032, 8, 15), "EUR", issue=dt.date(2022, 6, 21)), ASOF)
    p = dirty(f, c, -0.0031)
    assert zspread(f, c, p) == pytest.approx(-0.0031, abs=1e-12)
    assert dirty(f, c, zspread(f, c, p)) == pytest.approx(p, abs=1e-10)


def test_zero_coupon_bond_on_flat_curve_closed_form():
    r = 0.025
    flat = Curve([1.0, 30.0], [r, r])
    f = bond_cashflows(BondTerms(0.0, dt.date(2031, 2, 17), "EUR"), ASOF)   # 17 Feb 2031 is a Monday
    t = (dt.date(2031, 2, 17) - ASOF).days / 365
    p = 97.0
    assert zspread(f, flat, p) == pytest.approx(-np.log(p / 100) / t - r, abs=1e-13)


# ------------------------------------------------------------------ on the generated data
def _sample_days(cq, *curve_ids):
    """First, middle and last day on which every given curve has its full quote set and nothing was corrected."""
    s = cq[cq.curve_id.isin(curve_ids)].groupby("date").agg(n=("value", "size"), corr=("corrected", "any"))
    full = len(OIS_TENORS) + len(IRS_TENORS) * (len(curve_ids) - 1)
    days = s.index[(s.n == full) & ~s["corr"]]
    return [days[0], days[len(days) // 2], days[-1]]


@pytest.fixture(scope="module")
def cq():
    if not CQ_FILE.exists():
        pytest.skip("no canonical data")
    return pd.read_parquet(CQ_FILE)


def _q(cq, day, cid):
    s = cq[(cq.date == day) & (cq.curve_id == cid)]
    return list(s.tenor), s.value.to_numpy()


@pytest.mark.parametrize("ccy, ois, irs", [("EUR", "EUR.OIS.ESTR", "EUR.IRS.EURIBOR6M"),
                                           ("SEK", "SEK.OIS.SWESTR", "SEK.IRS.STIBOR3M"),
                                           ("USD", "USD.OIS.SOFR", None)])
def test_data_quotes_reprice_and_ois_recovers_truth(cq, ccy, ois, irs):
    from randr.marketdata.truth import ois_truth
    for day in _sample_days(cq, *[c for c in (ois, irs) if c]):
        d = pd.Timestamp(day).date()
        f = fit_ois(*_q(cq, day, ois), ois, d)
        assert np.abs(f.resid).max() < REPRICE
        truth = ois_truth(ccy, day)
        _pillars_close(f.curve, truth.zero(f.curve.t))
        # between pillars: monotone convex is no further from the truth than log-linear
        x = np.linspace(f.curve.t[0], f.curve.t[-1], 3000)
        ll = fit_ois(*_q(cq, day, ois), ois, d, interp="loglin").curve
        gap = lambda c: np.abs(c.zero(x) - truth.zero(x)).max()
        assert gap(f.curve) <= gap(ll)
        if irs:
            p = fit_proj(*_q(cq, day, irs), irs, f.curve, d)
            assert np.abs(p.resid).max() < REPRICE
