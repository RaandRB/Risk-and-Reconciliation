"""A8: the report pages share one style module; no page script carries CSS of its own."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from randr.dashboard import style

sys.path.insert(0, str(Path("scripts")))


def test_risk_page_script_has_no_css_of_its_own():
    for name in ("build_risk.py", "build_curves_surfaces.py"):
        src = Path("scripts", name).read_text()
        assert "<style>" not in src and "font-family" not in src, name


def test_stylesheets_read_and_the_shell_embeds_them():
    css = style.css("writeup", "curves", "risk")
    assert "font-family" in css
    page = style.shell("T", "lede", "<a>n</a>", "<section></section>", "f", styles=("writeup", "risk"))
    assert "<style>" in page and "<title>T</title>" in page and page.count("<section>") == 1


def test_dashboard_look_is_one_shared_sheet():
    css = style.css("randr")
    assert "light-dark(" in css and "--d3" in css and "--u3" in css           # tokens and sigma tints, both themes
    for sel in (".cell", ".flag", ".tag", ".verdict", ".stats", ".tabs", "dialog", ":focus-visible"):
        assert sel in css, sel
    assert "prefers-color-scheme" not in css                                  # never follows the OS


def test_market_page_inlines_the_shared_sheet_and_no_plotly():
    from randr.dashboard.market_data import build as B
    html = B.page({"cells": []})
    assert style.css("randr") in html and "plotly" not in html.lower() and "__DATA__" not in html


# ---- the risk dashboard (part 10): reports/risk.html in the quiet-map look, the explainer on its own page


def test_tint_steps_by_share_of_es():
    import build_risk as R
    assert R.tint(0.04) == "" and R.tint(-0.049) == ""
    assert R.tint(0.05) == "u1" and R.tint(0.2) == "u2" and R.tint(0.42) == "u3"          # steps at 5%, 15%, 30%: orange adds risk
    assert R.tint(-0.06) == "d1" and R.tint(-0.5) == "d3"                                    # blue hedges


def test_distribution_chart_puts_a_mark_at_its_value_and_a_bar_per_bin():
    import build_risk as R
    edges, cnt = np.linspace(-2, 2, 5), np.array([1.0, 2.0, 2.0, 1.0])
    svg = R.svg_dist(edges, cnt, [(0.0, "ES97.5", "es", "end")], "t", w=440, h=230)
    assert svg.count('class="bar"') == 4 and 'class="mk es"' in svg and ">ES97.5<" in svg
    x = float(svg.split('class="mk es" x1="')[1].split('"')[0])
    assert x == pytest.approx(40 + (0 + 2) / 4 * (440 - 40 - 10))                            # the middle of the plot area


def test_dashboard_shell_is_light_by_default_toggled_and_inlines_the_shared_sheet():
    page = style.dashboard("Risk", "asof", "verdict", "<div class=stat></div>", "<section></section>", "foot", script="/*js*/")
    assert style.css("randr") in page and '<meta name="color-scheme" content="light">' in page
    assert 'id="theme"' in page and "localStorage" in page and "/*js*/" in page
    assert "prefers-color-scheme" not in page and "plotly" not in page.lower()


def test_risk_pages_link_each_panel_to_the_writeup_and_the_dashboard_has_no_paragraph_of_method():
    import build_risk as R
    F, S = R.cached_figures()       # builds the figures when the cache is absent; never skips
    d, w = R.dash(F, S), R.writeup(F, S)
    for sec in ("dist", "contrib", "sens", "backtest"):
        assert f'href="{R.WRITEUP}#{sec}"' in d and f'<section id="{sec}">' in w, sec        # each panel's link lands on a section
    assert "\\[" not in d and "katex" not in d.lower()                                      # equations live on the write-up page
    assert f"{S['h'][1]['hl']['es975'] / 1e6:.2f}" in d.split("</h1>")[0]                  # the verdict carries the 1-day ES97.5


def test_every_panel_caption_has_at_most_two_sentences_and_dashboard_has_the_stats_grid_and_sections_in_order():
    """M2, M3: the first-screen stats in order, 13 position cells, two horizon charts (one hidden), and the section order grid, positions, dist, sens."""
    import re
    import build_risk as R
    F, S = R.cached_figures()
    d = R.dash(F, S)
    for cap in re.findall(r'<p class="cap">(.*?)</p>', d, flags=re.S):
        text = re.sub(r"<[^>]+>", "", cap)
        assert len(re.findall(r"[.!?](?=\s|$)", text)) <= 2, text
    labels = re.findall(r'<div class="stat"><div class="l">(.*?)</div>', d)
    assert labels == ["1-day ES97.5", "1-day VaR99", "5-day ES97.5", "5-day VaR99", "Base NAV", "Backtest"]
    assert d.count('<button type="button" class="cell') == len(S["h"][1]["contrib"]) == 13
    assert d.count('class="chart hz"') == 2 and d.count(" hidden>") == 2 and d.count('class="seg"') == 2     # the distribution and the position table each hide their 5-day block
    order = [d.index(k) for k in ('id="g-h"', 'id="p-h"', "P&amp;L distribution", "Sensitivities")]
    assert order == sorted(order)


def test_position_table_has_bars_for_es_vol_and_return_shares_for_both_horizons():
    """U1: weighted sd, Euler share of vol (sums to 1), mean and worst P&L per position; every measure is a bar, a zero share prints 0%."""
    import build_risk as R
    import randr.risk.reval as RV
    pnl = pd.DataFrame({"A": [-2.0, 0.0, 2.0, 0.0], "B": [1.0, 1.0, 1.0, 1.0], "C": [1.0, 0.0, -1.0, 0.0]})
    w = np.array([1.0, 2.0, 1.0, 0.0])
    RV_read, RV.read = RV.read, lambda *a, **k: (pnl, pd.Series({"A": 100.0, "B": 50.0, "C": 10.0}), w, np.zeros(4, bool))
    try:
        ps = R.pos_stats(1)
    finally:
        RV.read = RV_read
    assert ps.loc["A", "vol"] == pytest.approx(np.sqrt(2.0)) and ps.loc["A", "mean"] == pytest.approx(0.0) and ps.loc["A", "worst"] == -2.0
    assert ps.loc["B", "vol"] == 0.0 and ps.loc["B", "vshare"] == 0.0 and ps.loc["B", "mean"] == 1.0
    assert ps.vshare.sum() == pytest.approx(1.0) and ps.loc["A", "vshare"] == pytest.approx(2.0) and ps.loc["C", "vshare"] == pytest.approx(-1.0)    # tot = A + C = [-1, 0, 1]: cov 1 and -0.5 over var 0.5; C hedges
    assert R.pc(-0.0004, 1) == "0%" and R.pc(0.0, 1) == "0%" and R.pc(-0.012, 0) == "−1%"
    c = pd.DataFrame({"contrib": [10.0, -5.0, 1.0], "share": [0.6, -0.0001, 0.4], "type": ["BOND", "CASH", "OPT"]}, index=["A", "B", "C"])
    html = R.pos_table(c, ps, 1)
    assert html.count('class="b"') == 12 and html.index(">A<") < html.index(">C<") < html.index(">B<") and "−0%" not in html and 'class="neg"' in html
    both = R.pos_section(c, c, {1: ps, 5: ps})
    assert both.count('class="tbl-wrap hz"') == 2 and both.count(" hidden>") == 1 and both.count("data-k=") == 10


def test_report_shell_is_light_by_default_with_a_toggle_and_no_os_following():
    """M1: the explainer pages obey the same theme rule as the dashboard."""
    page = style.shell("T", "lede", "<a>n</a>", "<section></section>", "f")
    assert '<meta name="color-scheme" content="light">' in page and 'content="light dark"' not in page
    assert 'id="theme"' in page and "localStorage" in page
    for sheet in ("writeup", "curves"):
        assert "prefers-color-scheme" not in style.css(sheet)
    assert 'meta[name="color-scheme"][content="dark"]){color-scheme:dark}' in style.css("writeup")
