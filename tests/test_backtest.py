"""Part 8 (decision R4): the backtest tests. Known counts, known answers."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from randr.risk import backtest as bt
from randr.risk.measures import var_es


def test_kupiec_matches_the_hand_chi_square_value():
    # 5 exceptions in 250 days at 1%: LR = 2 [5 ln(0.02/0.01) + 245 ln(0.98/0.99)]
    hand = 2 * (5 * math.log(2) + 245 * math.log(0.98 / 0.99))
    k = bt.kupiec(250, 5, 0.01)
    assert k["lr"] == pytest.approx(hand, rel=1e-12) and hand == pytest.approx(1.9568, abs=1e-4)
    assert k["pvalue"] == pytest.approx(0.1619, abs=1e-4)                       # chi2(1) survival at 1.9568
    # 97.5%: 10 in 250 against 2.5%: LR = 2 [10 ln(0.04/0.025) + 240 ln(0.96/0.975)]
    assert bt.kupiec(250, 10, 0.025)["lr"] == pytest.approx(2 * (10 * math.log(1.6) + 240 * math.log(0.96 / 0.975)), rel=1e-12)
    assert bt.kupiec(250, 0, 0.01)["lr"] == pytest.approx(-2 * 250 * math.log(0.99))      # no exceptions: 0 ln 0 = 0


def test_christoffersen_matches_a_hand_sequence():
    h = [0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0]
    r = bt.christoffersen(h)
    assert (r["n00"], r["n01"], r["n10"], r["n11"]) == (8, 4, 4, 3)               # counted by hand from the 19 transitions
    p01, p11, p = 4 / 12, 3 / 7, 7 / 19

    def ll(k0, k1, q):
        return k1 * math.log(q) + k0 * math.log(1 - q)
    assert r["lr_ind"] == pytest.approx(-2 * (ll(12, 7, p) - ll(8, 4, p01) - ll(4, 3, p11)), rel=1e-12)
    clustered = bt.christoffersen([0] * 40 + [1] * 5 + [0] * 40)["lr_ind"]
    spread = bt.christoffersen(([0] * 17 + [1]) * 5)["lr_ind"]
    assert clustered > 3.84 > spread                                               # clustering is rejected at 5%, an even spread is not


def test_acerbi_szekely_is_near_zero_on_the_models_own_distribution():
    rng = np.random.default_rng(1)
    pnl = rng.standard_t(4, 20000) * 1e5                                           # the model's scenario P&L, equal weights
    w = np.full(len(pnl), 1 / len(pnl))
    v, e = var_es(pnl, w, 0.025)
    days = rng.choice(pnl, 20000)                                                  # 20,000 realised days from the same distribution
    z = bt.acerbi_szekely(days, np.full(len(days), v), np.full(len(days), e), 0.025)
    assert abs(z) < 0.05
    fat = bt.acerbi_szekely(days * 1.5, np.full(len(days), v), np.full(len(days), e), 0.025)
    assert fat < -0.3                                                              # a tail 50% fatter than forecast is flagged


def test_expected_rate_is_below_nominal_under_the_stress_blend():
    # 100 calm scenarios (weight 0.75 together) with P&L -1..-100 hundredths, 25 stress ones (0.25 together) all at -10: the blend's 1% VaR sits in the stress mass
    pnl = np.concatenate([-np.arange(1, 101) / 100.0, np.full(25, -10.0)])
    wt = np.concatenate([np.full(100, 0.75 / 100), np.full(25, 0.25 / 25)])
    stress = np.r_[np.zeros(100, bool), np.ones(25, bool)]
    f = bt.day_forecast(pnl, wt, stress)
    assert f["var99"] == pytest.approx(10.0) and f["exp99"] == 0.0                # no calm day is as bad as the stress days: expected rate 0, nominal 1%
    assert bt.expected_rate(pnl, wt, np.zeros(125, bool), 10.0) == pytest.approx(0.25 / 1.0)   # with no blend the same threshold is hit by the 25 scenarios' weight
    # a threshold at -0.9: calm scenarios at or below it are -0.9 ... -1.0, 11 of 100
    assert bt.expected_rate(pnl, wt, stress, 0.9) == pytest.approx(0.11)


def test_levels_and_subset_for_the_smoke_run():
    pnl = -np.arange(1, 201) / 100.0                                               # -0.01 ... -2.00, equal weights
    wt, st = np.full(200, 1 / 200), np.zeros(200, bool)
    f = bt.day_forecast(pnl, wt, st, bt.SMOKE_LEVELS)
    assert f["var95"] == pytest.approx(1.91, abs=0.011) and f["es95"] == pytest.approx(np.mean(np.arange(191, 201) / 100))      # the worst 10 of 200 (the cut is on a knife edge)
    assert f["var90"] == pytest.approx(1.81, abs=0.011) and f["exp90"] == pytest.approx(0.10, abs=0.006)
    assert set(bt.day_forecast(pnl, wt, st)) == {"var99", "es99", "exp99", "var975", "es975", "exp975"}
    class Sc:
        weights, stress = np.r_[np.full(80, 0.75 / 80), np.full(20, 0.25 / 20)], np.r_[np.zeros(80, bool), np.ones(20, bool)]
    a, b = bt.Subset(Sc, 40, seed=3), bt.Subset(Sc, 40, seed=3)
    assert (a.idx == b.idx).all() and len(a) == 40 and a.weights.sum() == pytest.approx(1.0)
    assert len(set(a.idx)) == 40 and 0.1 < a.stress.mean() < 0.45                  # drawn without replacement; the stress share stays near 25%
    days = pd.DataFrame(dict(real=[-2.5, 0.1, -0.2], var95=1.0, es95=2.0, exp95=0.05, var90=0.5, es90=1.0, exp90=0.1))
    s = bt.summary(days, "real", "", bt.SMOKE_LEVELS)
    assert s["95"]["kupiec"]["x"] == 1 and s["90"]["kupiec"]["x"] == 1 and "as90" in s


def test_factor_exceptions_count_the_realised_moves_outside_the_quantiles():
    moves = np.tile(np.arange(1, 101, dtype=float)[:, None], (1, 2))
    wt, stress = np.full(100, 0.01), np.zeros(100, bool)
    d = bt.factor_exceptions(moves, wt, stress, {"a": 0.5, "b": 100.0}, ["a", "b"], q=0.05)
    assert list(d.factor) == ["a", "b"] and d.lo[0] == 5.0 and d.hi[0] == 95.0   # weighted 5% and 95% quantiles of 1..100
    assert d.exp_lo[0] == pytest.approx(0.04) and d.exp_hi[0] == pytest.approx(0.05)      # strictly beyond: 1..4 are four scenarios, 96 to 100 five
    t = bt.factor_table(d)
    assert t.hits_lo["a"] == 1 and t.hits_hi["a"] == 0 and t.hits_hi["b"] == 1


def test_a_realised_zero_on_a_zero_quantile_is_a_tie_not_an_exception_and_expired_factors_are_left_out():
    moves = np.zeros((100, 2))
    moves[:, 1] = np.arange(-50, 50) / 10.0                                         # factor "live" moves; factor "gone" is all zero except one scenario
    moves[0, 0] = 1.0
    wt, stress = np.full(100, 0.01), np.zeros(100, bool)
    d = bt.factor_exceptions(moves, wt, stress, {"gone": 0.0, "live": 0.0}, ["gone", "live"], q=0.05, live={"live"})
    assert list(d.factor) == ["live"]
    d = bt.factor_exceptions(moves, wt, stress, {"gone": 0.0, "live": 0.0}, ["gone", "live"], q=0.05)
    g = bt.factor_table(d).loc["gone"]
    assert g.hits_lo == 0 and g.hits_hi == 0                                        # the realised 0 sits on the 0 quantiles: no hit in either tail (<= would count both)
    assert d.exp_lo[0] == 0.0 and d.exp_hi[0] == pytest.approx(0.01)                 # only the one scenario at +1 lies strictly above the 0 quantile


def test_live_factors_drop_the_dividend_years_the_snapshot_no_longer_has():
    snap = type("S", (), {"div_pts": {"INDEX.SPX": pd.Series([1.0, 2.0], index=[2025, 2026])}})()
    got = bt.live_factors(snap, ["div|INDEX.SPX|2024", "div|INDEX.SPX|2025", "div|INDEX.SPX|2026", "spot|INDEX.SPX"])
    assert got == {"div|INDEX.SPX|2025", "div|INDEX.SPX|2026", "spot|INDEX.SPX"}


def test_kupiec_is_infinite_not_a_warning_where_no_exception_is_expected():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        k = bt.kupiec(100, 2, 0.0)
        assert k["lr"] == math.inf and k["pvalue"] == 0.0
        assert bt.kupiec(100, 0, 0.0)["lr"] == pytest.approx(0.0)                    # nothing expected, nothing seen: fits


def test_summary_reads_kupiec_and_acerbi_szekely_at_the_averaged_expected_rate():
    # ten days, one exception of -3 against var 1 and es 2; the blend's expected rate is 0.02 on four days and 0.03 on six: mean 0.026
    exp = [0.02] * 4 + [0.03] * 6
    d = pd.DataFrame(dict(real=[-3.0] + [0.1] * 9, var975=1.0, es975=2.0, exp975=exp))
    s = bt.summary(d, "real", "", {"975": 0.025})
    assert s["975"]["kupiec"]["expected"] == pytest.approx(0.026) and s["975"]["kupiec_nominal"]["expected"] == 0.025
    assert s["as975"] == pytest.approx(-1.5 / (10 * 0.026) + 1.0)                    # at the nominal 0.025 it would be -5.0 and not -4.77


def test_period_cash_books_the_coupons_and_swap_payments_of_the_day():
    from randr.book import period_flows, state, to_sek
    from randr.market.snapshot import load_snapshot
    book = bt.held_book()

    def paid(t, tn):
        s = load_snapshot(pd.Timestamp(tn))
        return bt.period_cash(book, state(book, s.date), t, tn, s.fx), s
    assert paid("2026-05-11", "2026-05-12")[0] == 0.0                               # post-inception: State.cash settles coupons
    assert paid("2026-03-02", "2026-03-03")[0] == 0.0                               # post-inception: State.cash settles IRS payments
    p, s = paid("2025-05-11", "2025-05-12")                                         # pre-inception held_book(): delegates to period_flows in SEK
    flows = period_flows(book, state(book, s.date), "2025-05-11", "2025-05-12")
    assert flows["SEK"] > 0.0075 * 25_000_000                                       # SGB coupon + OMXS30 ex-dividend
    assert p == pytest.approx(sum(to_sek(s.fx, ccy) * amt for ccy, amt in flows.items()))


def test_a_day_before_the_inception_has_a_state_and_runs_the_day():
    from randr.book import state
    from randr.market.snapshot import load_snapshot
    from randr.pricing.ctx import PricingContext
    book = bt.held_book()
    st = state(book, pd.Timestamp("2023-11-02"))                                    # was an IndexError on every proxy day but four
    assert st.cash == pytest.approx({"SEK": book.cash_inception, "EUR": 0.0, "USD": 0.0}) and not any(st.knocked.values())
    row, fac = bt.run_day(book, pd.Timestamp("2023-11-02"), pd.Timestamp("2023-11-03"), False, None, PricingContext(), n_scen=3, levels=bt.SMOKE_LEVELS)
    s2 = load_snapshot(pd.Timestamp("2023-11-03"))
    expected_paid = bt.period_cash(book, state(book, s2.date), "2023-11-02", "2023-11-03", s2.fx)
    assert fac is None and row["n_scen"] == 3 and row["paid"] == pytest.approx(expected_paid) and row["paid"] > 0.0
    assert np.isfinite(row["real_p"]) and row["nav_p"] > 5e7


def test_christoffersen_on_a_sequence_too_short_to_have_a_transition():
    for h in ([], [1], [0]):
        r = bt.christoffersen(h)
        assert (r["n00"], r["n01"], r["n10"], r["n11"]) == (0, 0, 0, 0)
        assert math.isnan(r["lr_ind"]) and math.isnan(r["pvalue"])
    assert bt.christoffersen([0, 1])["n01"] == 1                                    # two days: one transition, no error
