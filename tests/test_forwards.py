"""Forwards (decisions C7, C1): hand-checked closed forms, and the equity forward against the listed futures."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from randr.canonical import market as canon
from randr.forwards.equity import div_profile, forward, implied_yield, pv_divs
from randr.forwards.fx import fx_forward
from randr.marketdata.listed import third_friday


class Flat:
    """A flat continuously compounded curve."""
    def __init__(self, r):
        self.r = r

    def df(self, t):
        return np.exp(-self.r * np.asarray(t, float))


D0 = pd.Timestamp("2026-01-02")
PROFILE = np.zeros(12)
PROFILE[5] = 1.0                                          # everything paid on 15 June


def test_profile_sums_to_one_and_follows_the_history():
    d = pd.date_range("2020-01-01", "2024-12-31", freq="D")
    pts = np.where((d.month == 5) & (d.day == 10), 3.0, 0.0) + np.where((d.month == 11) & (d.day == 3), 1.0, 0.0)
    p = div_profile(d, pts)
    assert p.sum() == pytest.approx(1.0) and p[4] == pytest.approx(0.75) and p[10] == pytest.approx(0.25)
    assert div_profile(d, np.zeros(len(d))).sum() == pytest.approx(1.0)              # no history: flat
    assert div_profile(d, pts, end=pd.Timestamp("2020-06-30").date())[4] == pytest.approx(1.0)


def test_pv_divs_hand_value():
    pts = pd.Series({2026: 60.0, 2027: 70.0})
    T15 = (pd.Timestamp("2026-06-15") - D0).days / 365.25
    T27 = (pd.Timestamp("2027-06-15") - D0).days / 365.25
    ois = Flat(0.03)
    got = pv_divs(pts, PROFILE, ois, [0.1, 1.0, 2.0], D0)
    assert got[0] == 0.0                                                          # nothing paid within a month
    assert got[1] == pytest.approx(60 * np.exp(-0.03 * T15))                     # one payment in the first year
    assert got[2] == pytest.approx(60 * np.exp(-0.03 * T15) + 70 * np.exp(-0.03 * T27))


def _flat_yield_points(S, r, q):
    """Index points per year (2026, 2027) and the monthly shares of 2026 for a market whose forward is S e^((r-q)T): a dividend paid at t carries
    S (e^(-q t_prev) - e^(-q t)) e^(r t), so that the PV of what is paid up to t is S (1 - e^(-q t)) and F = (S - PV)/P = S e^((r-q) t)."""
    tm = {(y, m): (pd.Timestamp(year=y, month=m, day=15) - D0).days / 365.25 for y in (2026, 2027) for m in range(1, 13)}
    amt, prev = {}, 0.0
    for k in sorted(tm):
        amt[k] = S * (np.exp(-q * prev) - np.exp(-q * tm[k])) * np.exp(r * tm[k])
        prev = tm[k]
    pts = pd.Series({y: sum(a for (yy, _), a in amt.items() if yy == y) for y in (2026, 2027)})
    a26 = np.array([amt[(2026, m)] for m in range(1, 13)])
    return pts, a26 / a26.sum(), tm


def test_flat_yield_forward_is_s_exp_r_minus_q():
    """q = 2%, r = 3%: F(T) = S e^((r-q)T) at payment dates in the first year (exact) and the second (the monthly shares are those of year 1,
    which differ from year 2's by up to 0.05% of F), and the yield the forward implies is q."""
    S, r, q = 4000.0, 0.03, 0.02
    pts, prof, tm = _flat_yield_points(S, r, q)
    ois = Flat(r)
    for key, tol in [((2026, 3), 1e-12), ((2026, 6), 1e-12), ((2026, 12), 1e-12), ((2027, 6), 1e-3), ((2027, 12), 1e-4)]:
        T = tm[key]
        F = forward(S, pts, prof, ois, [T], D0)[0]
        assert F == pytest.approx(S * np.exp((r - q) * T), rel=tol), key
    assert implied_yield(S, pts, prof, ois, [tm[(2026, 9)]], D0)[0] == pytest.approx(q, abs=1e-12)


def test_monthly_amounts_sum_to_the_annual_points():
    """With no discounting the PV of the dividends paid up to a date is the sum of the monthly amounts: the points of 2026 after its last
    payment, the points of both years after the last of 2027; and none are paid in a year the series does not list."""
    pts = pd.Series({2026: 60.0, 2027: 70.0})
    prof = np.arange(1, 13) / 78.0                                       # any shares summing to 1
    zero = Flat(0.0)
    t_dec26, t_dec27 = ((pd.Timestamp(year=y, month=12, day=15) - D0).days / 365.25 for y in (2026, 2027))
    assert prof.sum() == pytest.approx(1.0)
    assert pv_divs(pts, prof, zero, [t_dec26], D0)[0] == pytest.approx(60.0)
    assert pv_divs(pts, prof, zero, [t_dec27], D0)[0] == pytest.approx(130.0)
    assert pv_divs(pts, prof, zero, [t_dec27 + 1.0], D0)[0] == pytest.approx(130.0)
    assert forward(4000.0, pd.Series({2026: 0.0}), PROFILE, Flat(0.03), [2.0], D0)[0] == pytest.approx(4000.0 * np.exp(0.06))      # none: cost of carry


def test_fx_forward_is_covered_interest_parity():
    sek, eur = Flat(0.03), Flat(0.02)
    f = fx_forward(10.0, sek, eur, [2.0])[0]                    # 10 SEK per EUR: the forward rises with the rate gap
    assert f == pytest.approx(10.0 * np.exp(0.01 * 2.0))
    assert fx_forward(10.0, sek, sek, [5.0])[0] == pytest.approx(10.0)


# ------------------------------------------------------------------ against the market: FESX futures
FUT_TOL = 0.006             # relative; see test_forward_matches_listed_futures


def _gap(date):
    from randr.market.market import build_market
    from randr.market.snapshot import load_snapshot
    m = build_market(load_snapshot(date, vols=False))
    f = canon.load("data/canonical", "future_eod", start=date, end=date)
    f = f[f.instrument_id.str.startswith("FUT.FESX.")]
    exp = pd.to_datetime([third_friday(int(s[-6:-2]), int(s[-2:])) for s in f.instrument_id])
    T = np.array((exp - pd.Timestamp(date)).days / 365.25)
    keep = T > 0.02
    return f.settle_price.to_numpy()[keep] / m.index_fwd("INDEX.SX5E", T[keep]) - 1


@pytest.mark.parametrize("date", ["2022-04-26", "2024-08-13", "2026-11-27"])
def test_forward_matches_listed_futures(date):
    """The forward built from dividend points and the OIS curve stays within FUT_TOL of every FESX settlement (C7: futures are a check only).
    Measured on 21 days (every 60th business day, 2022 to 2026): the gap is 0.1% of the forward at the median and 0.52% at the worst (24 Aug
    2024, 3 quarters out, about 10 index points, a sixth of a year's dividends). It does not come from the code: the generator's vendor points
    carry their own random walk that the futures do not share, so the two sources differ by construction. FUT_TOL is the worst measured gap
    rounded up; a model bug moves the forward by much more (a missing year of dividends is 3%)."""
    gap = _gap(date)
    assert len(gap) >= 2 and np.abs(gap).max() < FUT_TOL
