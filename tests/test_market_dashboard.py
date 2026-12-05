"""The market data monitor's payload: sigma moves, tint buckets, level checks, lag flags and chart compaction, on known inputs."""
from __future__ import annotations

import numpy as np
import pandas as pd

from randr.dashboard.market_data import build as B


def _series(moves, start=100.0, days=None):
    days = days if days is not None else pd.bdate_range("2026-01-05", periods=len(moves) + 1)
    return pd.Series(np.concatenate([[start], start + np.cumsum(moves)]), index=days)


def test_sigma_is_rms_of_past_moves_excluding_today():
    s = _series([1.0, -1.0] * 10 + [3.0])          # past moves all size 1, today +3
    m = B.sigma_move(s, "diff")
    assert m["sd"] == 1.0 and m["move"] == 3.0 and m["z"] == 3.0
    assert B.sigma_move(s, "diff", window=4)["sd"] == 1.0
    assert B.sigma_move(s, "diff", scale=100)["move"] == 300.0     # rate in % to bp: z unchanged
    assert B.sigma_move(s, "diff", scale=100)["z"] == 3.0


def test_pct_mode_quotes_percent_change():
    s = pd.Series([100.0, 102.0, 100.98], index=pd.bdate_range("2026-03-02", periods=3))
    m = B.sigma_move(s, "pct")
    assert m["move"] == -1.0 and m["sd"] == 2.0 and m["z"] == -0.5


def test_gap_counts_business_days_and_flat_series_has_z_zero():
    s = pd.Series([4.0, 4.0, 4.0], index=pd.to_datetime(["2026-11-25", "2026-11-26", "2026-11-30"]))  # Thu, Fri skipped -> Mon
    m = B.sigma_move(s, "diff")
    assert m["gap"] == 2 and m["prev"] == "2026-11-26" and m["date"] == "2026-11-30"
    assert m["sd"] == 0.0 and m["z"] == 0.0


def test_tint_buckets():
    assert [B.tint(z) for z in (None, 0.0, 0.99, -1.0, 1.5, -2.0, 2.99, 3.0, -7.2)] == ["", "", "", "d1", "u1", "d2", "u2", "u3", "d3"]


def test_level_check_band_and_share_smaller():
    s = pd.Series(list(range(-50, 50)) + [10.0], index=pd.bdate_range("2026-01-05", periods=101))
    c = B.level_check(s, window=100)
    assert c["min"] == -50 and c["max"] == 49 and c["value"] == 10.0
    assert c["absPct"] == 19                        # |x| < 10: -9..9, 19 of 100 past days
    assert c["p5"] == round(float(np.percentile(np.arange(-50, 50), 5)), 2)


def test_behind_subtracts_the_feeds_lag():
    asof = pd.Timestamp("2026-11-27")               # Friday
    assert B.behind("2026-11-26", asof, 1) == 0       # a T+1 feed one day back is on time
    assert B.behind("2026-11-25", asof, 1) == 1
    assert B.behind("2026-11-27", asof, 0) == 0 and B.behind("2026-11-24", asof, 0) == 3


def test_compact_time_chart_stores_day_steps():
    ch = {"id": "c", "title": "t", "sub": "", "kind": "time", "unit": "%",
          "series": [{"name": "a", "slot": 1, "x": ["2021-11-29", "2021-11-30", "2021-12-03"], "y": [1, 2, 3]}]}
    t = B._compact(ch)["series"][0]
    assert t["dx"] == [18960, 1, 3] and t["y"] == [1, 2, 3] and "x" not in t
