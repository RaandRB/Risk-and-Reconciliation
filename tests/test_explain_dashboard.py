"""Part 4 truth tests: diagnostics, Taylor cross-check, model reserve, explain.html style & reconciliation."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd
import pytest

from randr.dashboard import style
from randr.explain.diagnostics import build_explain_data, hygiene_checks, model_reserve

sys.path.insert(0, str(Path("scripts")))


def test_build_explain_script_has_no_css_and_no_model_code():
    src = Path("scripts/build_explain.py").read_text(encoding="utf-8")
    assert "<style>" not in src and "font-family" not in src
    assert "build_market(" not in src and "assemble_market(" not in src and "calibrate(" not in src


def test_writeup_barrier_type_and_dynamic_stale_ids():
    import build_explain as E

    D = {
        "window": {
            "n_days": 2,
            "start": pd.Timestamp("2026-01-02"),
            "end": pd.Timestamp("2026-01-05"),
            "nav_start": 100_000.0,
            "nav_end": 101_000.0,
            "cum_return": 0.01,
            "cum_pnl_sek": 1000.0,
            "mtd_days": 2,
            "mtd_return": 0.01,
            "mtd_pnl_sek": 1000.0,
            "max_det_unexplained_bp": 0.01,
            "max_mc_unexplained_bp": 0.5,
            "max_l1_residual": 1e-16,
        },
        "full_wf": {
            "l1_sek": {"price": 1000.0, "fx": 0.0, "carry": 0.0, "other": 0.0},
            "l2_sek": {"Spot": 1000.0, "Rates": 0.0, "ZSpread": 0.0, "Time": 0.0, "Vol": 0.0, "Div": 0.0, "FX": 0.0, "unexplained": 0.0},
        },
        "hygiene": {
            "stale": pd.DataFrame([{"id": "EQ.TEST"}]),
            "counts": {"stale": 1, "flips": 0, "large_moves": 0, "barrier_hits": 0, "events": 0},
        },
    }
    html = E.writeup(D)
    assert "down-and-in barrier" in html
    assert "down-and-out" not in html
    assert "1 flagged on EQ.TEST" in html
    assert "EQ.SPX" not in html


def test_hygiene_checks_and_model_reserve_on_known_inputs():
    l1 = pd.DataFrame(
        [
            {"date": "2026-01-02", "id": "EQ.A", "type": "INDEX", "ccy": "SEK", "qty_prev": 10.0, "qty": 10.0, "local_prev": 100.0, "local": 100.0, "fx_rate": 1.0, "nav_prev": 1000.0, "price": 0.0, "fx": 0.0, "flow": 0.0, "pnl_sek": 0.0, "bench_local": float("nan")},
            {"date": "2026-01-02", "id": "BARRIER.A", "type": "BARRIER", "ccy": "EUR", "qty_prev": 1.0, "qty": 1.0, "local_prev": 10.0, "local": 12.0, "fx_rate": 10.0, "nav_prev": 1000.0, "price": 0.02, "fx": 0.0, "flow": 0.0, "pnl_sek": 20.0, "bench_local": 9.5},
            {"date": "2026-01-02", "id": "IRS.A", "type": "IRS", "ccy": "SEK", "qty_prev": 1.0, "qty": 1.0, "local_prev": -5.0, "local": 3.0, "fx_rate": 1.0, "nav_prev": 1000.0, "price": 0.008, "fx": 0.0, "flow": 0.0, "pnl_sek": 8.0, "bench_local": float("nan")},
        ]
    )
    l1["date"] = pd.to_datetime(l1["date"])
    l2 = pd.DataFrame(
        [{"date": pd.Timestamp("2026-01-02"), "id": "BARRIER.A", "price_l1": 0.02, "Spot": 0.02, "unexplained_bp": 0.1, "tags": "knock_in"}]
    )

    hy = hygiene_checks(l1, l2, large_move_bp=50.0)
    assert hy["counts"]["stale"] == 1 and hy["stale"].iloc[0]["id"] == "EQ.A"
    assert hy["counts"]["flips"] == 1 and hy["flips"].iloc[0]["id"] == "IRS.A"
    assert hy["counts"]["large_moves"] == 2
    assert hy["counts"]["barrier_hits"] == 1

    detail, summary = model_reserve(l1)
    assert len(detail) == 1 and len(summary) == 1
    assert summary.iloc[0]["end_reserve_local"] == pytest.approx(2.5)
    assert summary.iloc[0]["end_reserve_sek"] == pytest.approx(25.0)


@pytest.mark.slow
def test_explain_dashboard_and_writeup_reconcile_and_match_style():
    import build_explain as E

    D = build_explain_data()
    html = E.dash(D)
    writeup = E.writeup(D)

    assert style.css("randr", "explain") in html
    assert '<meta name="color-scheme" content="light">' in html
    assert "prefers-color-scheme" not in html and "plotly" not in html.lower()
    assert "\\[" not in html and "katex" not in html.lower()

    for sec in ("waterfall", "nav", "contrib", "reconcile", "hygiene", "taylor", "reserve"):
        assert f'href="{E.WRITEUP}#{sec}"' in html and f'<section id="{sec}">' in writeup, sec

    for cap in re.findall(r'<p class="cap">(.*?)</p>', html, flags=re.S):
        text = re.sub(r"<[^>]+>", "", cap)
        assert len(re.findall(r"[.!?](?=\s|$)", text)) <= 2, text

    w = D["window"]
    assert w["max_l1_residual"] < 1e-10
    assert w["max_det_unexplained_bp"] < 0.05
    assert w["max_mc_unexplained_bp"] < 10.0
    assert D["linked_full"]["id"]["contrib"].sum() == pytest.approx(w["cum_return"], abs=1e-12)
    assert D["linked_full"]["id"]["pnl_sek"].sum() == pytest.approx(w["cum_pnl_sek"], abs=1e-6)
    assert D["linked_mtd"]["id"]["contrib"].sum() == pytest.approx(w["mtd_return"], abs=1e-12)
    assert D["linked_mtd"]["id"]["pnl_sek"].sum() == pytest.approx(w["mtd_pnl_sek"], abs=1e-6)
    assert len(D["reserve_summary"]) == 2
    assert len(D["taylor"]) == 15
    assert 'class="grp-row"' in html and 'class="child-row"' in html
    assert 'aria-sort="none"' in html and "aria-expanded=\"true\"" in html
    assert len(D["daily"]) == 241 and 'id="day-pick"' in html and 'id="day-l1-tbl"' in html and 'id="day-l2-tbl"' in html
