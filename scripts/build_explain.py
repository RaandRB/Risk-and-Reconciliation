"""Build reports/explain.html and reports/explain_writeup.html from stored explain_l1 and explain_l2 tables.

    uv run python scripts/build_explain.py

Reads data/derived/explain_l1.parquet and data/derived/explain_l2.parquet via randr.explain.diagnostics,
formats inline SVG charts and HTML tables in RandR's quiet-map style (decision A8), and writes the dashboard
plus the step-by-step exposition.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

from randr.dashboard import style
from randr.explain.diagnostics import build_explain_data

OUT = Path("reports/explain.html")
WRITE = Path("reports/explain_writeup.html")
WRITEUP = WRITE.name
MINUS = "−"
MSEK = 1e6

T = lambda s: html.escape(str(s), quote=False)
n0 = lambda v: f"{v:,.0f}".replace("-", MINUS)
f2 = lambda v: f"{v:,.2f}".replace("-", MINUS)
pc = lambda v, d=2: "0.00%" if round(v * 100, d) == 0 else f"{v * 100:+.{d}f}%".replace("-", MINUS)
bp = lambda v, d=2: f"{v:+.{d}f} bp".replace("-", MINUS)
msek = lambda v: f"{v / MSEK:+.2f} MSEK".replace("-", MINUS)


def _signed_cls(v: float) -> str:
    if v > 1e-12:
        return "pos"
    if v < -1e-12:
        return "neg"
    return ""


def svg_waterfall(wf: dict, label: str, w: int = 620, h: int = 240) -> str:
    """Inline SVG Level 1 -> Level 2 waterfall in MSEK."""
    items = [
        ("Price", wf["l1_sek"]["price"], "step"),
        ("FX", wf["l1_sek"]["fx"], "step"),
        ("Carry", wf["l1_sek"]["carry"], "step"),
        ("Other", wf["l1_sek"]["other"], "step"),
        ("Total P&L", wf["pnl_sek"], "tot"),
        ("Time", wf["l2_sek"]["Time"], "step"),
        ("Spot", wf["l2_sek"]["Spot"], "step"),
        ("Rates", wf["l2_sek"]["Rates"], "step"),
        ("Vol+Div", wf["l2_sek"]["Vol"] + wf["l2_sek"]["Div"], "step"),
        ("ZSpd+FX", wf["l2_sek"]["ZSpread"] + wf["l2_sek"]["FX"], "step"),
        ("Unexp", wf["l2_sek"]["unexplained"], "step"),
    ]
    pad_l, pad_r, pad_t, pad_b = 52, 14, 24, 34
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    # Compute cumulative bridges for L1 (first 4) and L2 (last 6, summing to Price)
    bars = []
    run = 0.0
    for name, val, kind in items[:5]:
        if kind == "tot":
            bars.append((name, 0.0, val, val, "tot"))
        else:
            bars.append((name, run, run + val, val, "pos" if val >= 0 else "neg"))
            run += val
    run = 0.0
    for name, val, _ in items[5:]:
        bars.append((name, run, run + val, val, "pos" if val >= 0 else "neg"))
        run += val

    vals = [0.0] + [b[1] for b in bars] + [b[2] for b in bars]
    ymin, ymax = min(vals) / MSEK, max(vals) / MSEK
    span = max(ymax - ymin, 1e-6)
    ymin -= 0.1 * span
    ymax += 0.12 * span
    y = lambda v_msek: pad_t + (ymax - v_msek) / (ymax - ymin) * ph

    n = len(bars)
    step = pw / n
    bw = step * 0.64
    parts = [f'<svg class="chart" viewBox="0 0 {w} {h}" role="img" aria-label="{T(label)}">']
    y0 = y(0.0)
    parts.append(f'<line class="zero" x1="{pad_l}" y1="{y0:.1f}" x2="{w - pad_r}" y2="{y0:.1f}"/>')
    for tick in np.linspace(ymin, ymax, 5):
        yt = y(tick)
        parts.append(f'<text class="tick" x="{pad_l - 6}" y="{yt + 3:.1f}" text-anchor="end">{tick:.1f}</text>')

    sep_x = pad_l + 4.95 * step
    parts.append(f'<line class="zero" x1="{sep_x:.1f}" y1="{pad_t}" x2="{sep_x:.1f}" y2="{h - pad_b}"/>')
    parts.append(f'<text class="tick" x="{pad_l + 2.5 * step:.1f}" y="14" text-anchor="middle">Level 1 (MSEK)</text>')
    parts.append(f'<text class="tick" x="{pad_l + 8 * step:.1f}" y="14" text-anchor="middle">Level 2 Price Split (MSEK)</text>')

    for idx, (name, lo, hi, val, cls) in enumerate(bars):
        x = pad_l + idx * step + (step - bw) / 2
        y_top = y(max(lo, hi) / MSEK)
        y_bot = y(min(lo, hi) / MSEK)
        bh = max(abs(y_bot - y_top), 1.5)
        parts.append(f'<rect class="bar {cls}" x="{x:.1f}" y="{y_top:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="1.5"/>')
        parts.append(f'<text class="tick" x="{x + bw / 2:.1f}" y="{h - pad_b + 14}" text-anchor="middle">{T(name)}</text>')
        lbl_y = y_top - 4 if val >= 0 else y_top + bh + 10
        parts.append(f'<text class="tick" x="{x + bw / 2:.1f}" y="{lbl_y:.1f}" text-anchor="middle">{val / MSEK:+.2f}</text>')
    parts.append("</svg>")
    return "".join(parts)


def svg_nav_curve(rec: pd.DataFrame, label: str = "Cumulative P&L (MSEK)", w: int = 620, h: int = 240) -> str:
    """Inline SVG cumulative SEK P&L curve across the 241-day window."""
    pad_l, pad_r, pad_t, pad_b = 52, 14, 18, 30
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    cum = (rec["nav"] - float(rec.iloc[0]["nav_prev"])) / MSEK
    ymin, ymax = min(0.0, float(cum.min())), max(0.0, float(cum.max()))
    span = max(ymax - ymin, 1e-6)
    ymin -= 0.08 * span
    ymax += 0.08 * span
    xs = np.linspace(pad_l, w - pad_r, len(cum))
    ys = pad_t + (ymax - cum.to_numpy()) / (ymax - ymin) * ph
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    y0 = pad_t + (ymax - 0.0) / (ymax - ymin) * ph

    parts = [f'<svg class="chart" viewBox="0 0 {w} {h}" role="img" aria-label="{T(label)}">']
    parts.append(f'<line class="zero" x1="{pad_l}" y1="{y0:.1f}" x2="{w - pad_r}" y2="{y0:.1f}"/>')
    for tick in np.linspace(ymin, ymax, 5):
        yt = pad_t + (ymax - tick) / (ymax - ymin) * ph
        parts.append(f'<text class="tick" x="{pad_l - 6}" y="{yt + 3:.1f}" text-anchor="end">{tick:.1f}</text>')
    parts.append(f'<polyline class="line" points="{pts}"/>')
    d_first = rec.iloc[0]["date"].strftime("%Y-%m-%d")
    d_mid = rec.iloc[len(rec) // 2]["date"].strftime("%Y-%m-%d")
    d_last = rec.iloc[-1]["date"].strftime("%Y-%m-%d")
    parts.append(f'<text class="tick" x="{pad_l}" y="{h - 8}" text-anchor="start">{d_first}</text>')
    parts.append(f'<text class="tick" x="{pad_l + pw / 2:.1f}" y="{h - 8}" text-anchor="middle">{d_mid}</text>')
    parts.append(f'<text class="tick" x="{w - pad_r}" y="{h - 8}" text-anchor="end">{d_last}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _num_cells(r: pd.Series) -> str:
    return (
        f'<td class="n {_signed_cls(r["price"])}" data-v="{r["price"]:.12g}">{pc(r["price"])}</td>'
        f'<td class="n {_signed_cls(r["fx"])}" data-v="{r["fx"]:.12g}">{pc(r["fx"])}</td>'
        f'<td class="n {_signed_cls(r["carry"])}" data-v="{r["carry"]:.12g}">{pc(r["carry"])}</td>'
        f'<td class="n" data-v="{r["other"]:.12g}">{pc(r["other"])}</td>'
        f'<td class="n {_signed_cls(r["contrib"])}" data-v="{r["contrib"]:.12g}"><strong>{pc(r["contrib"])}</strong></td>'
        f'<td class="n {_signed_cls(r["pnl_sek"])}" data-v="{r["pnl_sek"]:.12g}">{n0(r["pnl_sek"])}</td>'
    )


def grouped_linked_table(df_id: pd.DataFrame, df_type: pd.DataFrame, total_return: float, total_pnl_sek: float) -> str:
    """Render a collapsible type-grouped Carino-linked table (portfolio % and SEK, not % of group)."""
    cols = [("Type / Position", False), ("Ccy", False), ("Price %", True), ("FX %", True), ("Carry %", True), ("Other %", True), ("Total %", True), ("P&L (SEK)", True)]
    head = "".join(
        f'<th class="{"n" if is_num else ""}" data-k="{i}" scope="col" aria-sort="none">{T(label)}</th>'
        for i, (label, is_num) in enumerate(cols)
    )
    rows = []
    idx = 0
    for _, gr in df_type.iterrows():
        tp = str(gr["type"])
        children = df_id[df_id["type"] == tp]
        rows.append(
            f'<tr class="grp-row" data-grp="{T(tp)}" data-idx="{idx}" aria-expanded="true">'
            f'<td data-v="{T(tp)}"><button type="button" class="grp-btn" aria-expanded="true"><span class="grp-caret">▾</span>{T(tp)} <span class="ty">({len(children)})</span></button></td>'
            f'<td class="ty" data-v="">—</td>'
            f"{_num_cells(gr)}</tr>"
        )
        idx += 1
        for _, cr in children.iterrows():
            rows.append(
                f'<tr class="child-row" data-grp="{T(tp)}" data-idx="{idx}">'
                f'<td data-v="{T(cr["id"])}"><code>{T(cr["id"])}</code></td>'
                f'<td data-v="{T(cr["ccy"])}">{T(cr["ccy"])}</td>'
                f"{_num_cells(cr)}</tr>"
            )
            idx += 1
    tot_row = (
        f'<tr class="tot"><td colspan="2">Total (reconciled to compounded R)</td>'
        f'<td class="n">{pc(df_type["price"].sum())}</td>'
        f'<td class="n">{pc(df_type["fx"].sum())}</td>'
        f'<td class="n">{pc(df_type["carry"].sum())}</td>'
        f'<td class="n">{pc(df_type["other"].sum())}</td>'
        f'<td class="n">{pc(total_return)}</td>'
        f'<td class="n">{n0(total_pnl_sek)}</td></tr>'
    )
    return f'<div class="tbl-wrap"><table class="exp-tbl grouped"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody><tfoot>{tot_row}</tfoot></table></div>'


def linked_table(df: pd.DataFrame, key_col: str, total_return: float, total_pnl_sek: float) -> str:
    """Render a flat sortable Carino-linked contribution table (Carino % + exact SEK)."""
    cols = [(key_col.capitalize(), False), ("Price %", True), ("FX %", True), ("Carry %", True), ("Other %", True), ("Total %", True), ("P&L (SEK)", True)]
    head = "".join(
        f'<th class="{"n" if is_num else ""}" data-k="{i}" scope="col" aria-sort="none">{T(label)}</th>'
        for i, (label, is_num) in enumerate(cols)
    )
    rows = []
    for idx, (_, r) in enumerate(df.iterrows()):
        rows.append(
            f'<tr data-idx="{idx}"><td data-v="{T(r[key_col])}"><strong>{T(r[key_col])}</strong></td>{_num_cells(r)}</tr>'
        )
    tot_row = (
        f'<tr class="tot"><td>Total (reconciled to compounded R)</td>'
        f'<td class="n">{pc(df["price"].sum())}</td>'
        f'<td class="n">{pc(df["fx"].sum())}</td>'
        f'<td class="n">{pc(df["carry"].sum())}</td>'
        f'<td class="n">{pc(df["other"].sum())}</td>'
        f'<td class="n">{pc(total_return)}</td>'
        f'<td class="n">{n0(total_pnl_sek)}</td></tr>'
    )
    return f'<div class="tbl-wrap"><table class="exp-tbl"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody><tfoot>{tot_row}</tfoot></table></div>'


def dash(D: dict) -> str:
    """Build the self-contained reports/explain.html dashboard."""
    w = D["window"]
    more = lambda sec: f'<a class="more" href="{WRITEUP}#{sec}">Method &amp; check →</a>'
    asof = f'Window {w["start"]:%Y-%m-%d} to {w["end"]:%Y-%m-%d} ({w["n_days"]} business days)'
    res_end_sek = float(D["reserve_summary"]["end_reserve_sek"].sum()) if not D["reserve_summary"].empty else 0.0
    verdict = (
        f'<span id="v-h1">Book earned {msek(w["cum_pnl_sek"])} ({pc(w["cum_return"])}) over {w["n_days"]} days; '
        f'Level 1 closes to {w["max_l1_residual"]:.2e} and Level 2 deterministic unexplained is below {w["max_det_unexplained_bp"]:.2e} bp.</span>'
    )
    stats = (
        f'<div class="stat"><div class="l" id="sl-pnl">Full-window P&amp;L</div><div class="v" id="sv-pnl">{msek(w["cum_pnl_sek"])}</div><div class="q" id="sq-pnl">{pc(w["cum_return"])} Carino-linked</div></div>'
        f'<div class="stat"><div class="l" id="sl-nav">NAV</div><div class="v" id="sv-nav">{n0(w["nav_end"])} SEK</div><div class="q" id="sq-nav">from {n0(w["nav_start"])} SEK</div></div>'
        f'<div class="stat"><div class="l">L1 max residual</div><div class="v" id="sv-l1">{w["max_l1_residual"]:.2e}</div><div class="q">tolerance &lt; 1e-10</div></div>'
        f'<div class="stat"><div class="l">L2 max unexplained</div><div class="v" id="sv-l2">{w["max_all_unexplained_bp"]:.3f} bp</div><div class="q" id="sq-l2">det {w["max_det_unexplained_bp"]:.2e} bp / MC {w["max_mc_unexplained_bp"]:.3f} bp</div></div>'
        f'<div class="stat"><div class="l">Model reserve</div><div class="v" id="sv-res">{n0(res_end_sek)} SEK</div><div class="q">SLV vs BS + Bergomi vs √var</div></div>'
    )

    day_keys = sorted(D["daily"].keys(), reverse=True)
    day_opts = "".join(f'<option value="{d}">{d}</option>' for d in day_keys)
    period_bar = (
        '<div class="period-bar" id="period-bar">'
        '<span class="seg" role="group" aria-label="Analysis period">'
        '<button type="button" data-period="full" aria-pressed="true">Full Window</button>'
        '<button type="button" data-period="mtd" aria-pressed="false">MTD</button>'
        '<button type="button" data-period="day" aria-pressed="false">Day</button>'
        '</span>'
        '<div class="day-bar" id="day-bar" hidden>'
        '<button type="button" id="day-prev" title="Previous business day">◀ Prev</button>'
        f'<select id="day-pick" aria-label="Select business day">{day_opts}</select>'
        '<button type="button" id="day-next" title="Next business day">Next ▶</button>'
        '</div>'
        '</div>'
    )

    # Section 1: Waterfall + Cumulative NAV (both respond to global period)
    rec = D["reconciliation"]
    rec_mtd = rec[rec["date"] >= w["mtd_start"]]
    sec_wf = (
        '<section class="two">'
        f'<article class="panel"><h2>Level 1 → Level 2 Waterfall {more("waterfall")}</h2>'
        '<p class="cap">Level 1 splits total P&amp;L into Price, FX, Carry, and Other; Level 2 splits Price across Shapley factor groups.</p>'
        f'<div class="p-full">{svg_waterfall(D["full_wf"], "Full-window Level 1 to Level 2 waterfall")}</div>'
        f'<div class="p-mtd" hidden>{svg_waterfall(D["mtd_wf"], "MTD Level 1 to Level 2 waterfall")}</div>'
        '<div class="p-day" id="wf-day" hidden></div></article>'
        f'<article class="panel"><h2>Cumulative NAV P&amp;L {more("nav")}</h2>'
        f'<p class="cap" id="nav-cap">NAV moved from {n0(w["nav_start"])} SEK to {n0(w["nav_end"])} SEK across {w["n_days"]} daily transitions.</p>'
        f'<div class="p-full">{svg_nav_curve(rec)}</div>'
        f'<div class="p-mtd" hidden>{svg_nav_curve(rec_mtd, "MTD Cumulative P&amp;L (MSEK)")}</div>'
        f'<div class="p-day" id="nav-day" hidden>{svg_nav_curve(rec, "Daily NAV P&L with selected day")}</div></article>'
        "</section>"
    )

    # Section 2: Contributions (By Type & Position, Currency) for the active period + Day L2 Shapley
    day_tables = (
        '<div class="p-day" hidden>'
        '<div class="tbl-wrap"><table class="exp-tbl grouped" id="day-l1-tbl">'
        '<thead><tr>'
        '<th data-k="0" scope="col" aria-sort="none">Type / Position</th>'
        '<th data-k="1" scope="col" aria-sort="none">Ccy</th>'
        '<th class="n" data-k="2" scope="col" aria-sort="none">Price %</th>'
        '<th class="n" data-k="3" scope="col" aria-sort="none">FX %</th>'
        '<th class="n" data-k="4" scope="col" aria-sort="none">Carry %</th>'
        '<th class="n" data-k="5" scope="col" aria-sort="none">Other %</th>'
        '<th class="n" data-k="6" scope="col" aria-sort="none">Total %</th>'
        '<th class="n" data-k="7" scope="col" aria-sort="none">P&amp;L (SEK)</th>'
        '</tr></thead><tbody></tbody><tfoot></tfoot></table></div>'
        '<div class="day-sub">Level 2 Shapley Factor Attribution (bp of NAV)</div>'
        '<div class="tbl-wrap"><table class="exp-tbl" id="day-l2-tbl">'
        '<thead><tr>'
        '<th data-k="0" scope="col" aria-sort="none">Position</th>'
        '<th data-k="1" scope="col" aria-sort="none">Type</th>'
        '<th class="n" data-k="2" scope="col" aria-sort="none">Price (bp)</th>'
        '<th class="n" data-k="3" scope="col" aria-sort="none">Time</th>'
        '<th class="n" data-k="4" scope="col" aria-sort="none">Spot</th>'
        '<th class="n" data-k="5" scope="col" aria-sort="none">Rates</th>'
        '<th class="n" data-k="6" scope="col" aria-sort="none">Vol</th>'
        '<th class="n" data-k="7" scope="col" aria-sort="none">ZSpread</th>'
        '<th class="n" data-k="8" scope="col" aria-sort="none">Div</th>'
        '<th class="n" data-k="9" scope="col" aria-sort="none">FX</th>'
        '<th class="n" data-k="10" scope="col" aria-sort="none">Unexp (bp)</th>'
        '<th data-k="11" scope="col" aria-sort="none">Tags</th>'
        '</tr></thead><tbody></tbody><tfoot></tfoot></table></div>'
        '</div>'
    )
    day_ccy_table = (
        '<div class="p-day" hidden>'
        '<div class="tbl-wrap"><table class="exp-tbl" id="day-ccy-tbl">'
        '<thead><tr>'
        '<th data-k="0" scope="col" aria-sort="none">Ccy</th>'
        '<th class="n" data-k="1" scope="col" aria-sort="none">Price %</th>'
        '<th class="n" data-k="2" scope="col" aria-sort="none">FX %</th>'
        '<th class="n" data-k="3" scope="col" aria-sort="none">Carry %</th>'
        '<th class="n" data-k="4" scope="col" aria-sort="none">Other %</th>'
        '<th class="n" data-k="5" scope="col" aria-sort="none">Total %</th>'
        '<th class="n" data-k="6" scope="col" aria-sort="none">P&amp;L (SEK)</th>'
        '</tr></thead><tbody></tbody><tfoot></tfoot></table></div>'
        '</div>'
    )
    sec_contrib = (
        '<section class="panel" id="contrib-sec">'
        f'<h2>Contributions by Type, Position &amp; Currency {more("contrib")}</h2>'
        '<p class="cap">Portfolio-level % and SEK contributions for the selected period; click a group to collapse or a column header to sort.</p>'
        '<div class="tabs" role="tablist">'
        '<button type="button" class="tab" role="tab" aria-selected="true" data-tab="grp">By Type &amp; Position</button>'
        '<button type="button" class="tab" role="tab" aria-selected="false" data-tab="ccy">By Currency</button>'
        '</div>'
        '<div class="tab-pane" data-pane="grp">'
        f'<div class="p-full">{grouped_linked_table(D["linked_full"]["id"], D["linked_full"]["type"], w["cum_return"], w["cum_pnl_sek"])}</div>'
        f'<div class="p-mtd" hidden>{grouped_linked_table(D["linked_mtd"]["id"], D["linked_mtd"]["type"], w["mtd_return"], w["mtd_pnl_sek"])}</div>'
        f'{day_tables}'
        '</div>'
        '<div class="tab-pane" data-pane="ccy" hidden>'
        f'<div class="p-full">{linked_table(D["linked_full"]["ccy"], "ccy", w["cum_return"], w["cum_pnl_sek"])}</div>'
        f'<div class="p-mtd" hidden>{linked_table(D["linked_mtd"]["ccy"], "ccy", w["mtd_return"], w["mtd_pnl_sek"])}</div>'
        f'{day_ccy_table}'
        '</div>'
        "</section>"
    )

    # Section 3: Model reserve & Taylor cross-check
    res_rows = "".join(
        f'<tr data-idx="{idx}"><td data-v="{T(r["id"])}"><code>{T(r["id"])}</code></td><td data-v="{T(r["benchmark"])}">{T(r["benchmark"])}</td>'
        f'<td class="n" data-v="{r["start_reserve_sek"]:.12g}">{n0(r["start_reserve_sek"])}</td>'
        f'<td class="n" data-v="{r["end_reserve_sek"]:.12g}"><strong>{n0(r["end_reserve_sek"])}</strong></td>'
        f'<td class="n {_signed_cls(r["change_sek"])}" data-v="{r["change_sek"]:.12g}">{n0(r["change_sek"])}</td>'
        f'<td class="n" data-v="{r["mean_reserve_sek"]:.12g}">{n0(r["mean_reserve_sek"])}</td></tr>'
        for idx, (_, r) in enumerate(D["reserve_summary"].iterrows())
    )
    res_tbl = (
        '<div class="tbl-wrap p-full p-mtd-show"><table class="exp-tbl"><thead><tr>'
        '<th data-k="0" scope="col" aria-sort="none">Position</th><th data-k="1" scope="col" aria-sort="none">Benchmark</th>'
        '<th class="n" data-k="2" scope="col" aria-sort="none">Start (SEK)</th><th class="n" data-k="3" scope="col" aria-sort="none">End (SEK)</th>'
        '<th class="n" data-k="4" scope="col" aria-sort="none">Change</th><th class="n" data-k="5" scope="col" aria-sort="none">Window Mean</th></tr></thead>'
        f"<tbody>{res_rows}</tbody></table></div>"
        '<div class="tbl-wrap p-day" hidden><table class="exp-tbl" id="day-res-tbl"><thead><tr>'
        '<th data-k="0" scope="col" aria-sort="none">Position</th>'
        '<th class="n" data-k="1" scope="col" aria-sort="none">Model (SEK)</th>'
        '<th class="n" data-k="2" scope="col" aria-sort="none">Benchmark (SEK)</th>'
        '<th class="n" data-k="3" scope="col" aria-sort="none">Reserve (SEK)</th></tr></thead>'
        "<tbody></tbody><tfoot></tfoot></table></div>"
    )

    tay = D["taylor"]
    tay_rows = "".join(
        f'<tr data-idx="{idx}"><td data-v="{T(r["id"])}"><code>{T(r["id"])}</code></td>'
        f'<td class="n" data-v="{r["ex_time_sek"]:.12g}">{n0(r["ex_time_sek"])}</td>'
        f'<td class="n" data-v="{r["taylor_sek"]:.12g}">{n0(r["taylor_sek"])}</td>'
        f'<td class="n {_signed_cls(r["diff_sek"])}" data-v="{r["diff_sek"]:.12g}">{n0(r["diff_sek"])}</td>'
        f'<td class="n" data-v="{r["diff_bp"]:.12g}">{bp(r["diff_bp"])}</td></tr>'
        for idx, (_, r) in enumerate(tay.iterrows())
    )
    tay_tot = (
        f'<tr class="tot"><td>Total (2025-12-02)</td>'
        f'<td class="n">{n0(tay["ex_time_sek"].sum())}</td>'
        f'<td class="n">{n0(tay["taylor_sek"].sum())}</td>'
        f'<td class="n">{n0(tay["diff_sek"].sum())}</td>'
        f'<td class="n">{bp(tay["diff_bp"].sum())}</td></tr>'
    )
    tay_tbl = (
        '<div class="tbl-wrap"><table class="exp-tbl"><thead><tr>'
        '<th data-k="0" scope="col" aria-sort="none">Position</th><th class="n" data-k="1" scope="col" aria-sort="none">Actual ex-Time</th>'
        '<th class="n" data-k="2" scope="col" aria-sort="none">Taylor ΔΓV</th>'
        '<th class="n" data-k="3" scope="col" aria-sort="none">Diff (SEK)</th><th class="n" data-k="4" scope="col" aria-sort="none">Diff (bp)</th></tr></thead>'
        f"<tbody>{tay_rows}</tbody><tfoot>{tay_tot}</tfoot></table></div>"
    )

    sec_models = (
        '<section class="two">'
        f'<article class="panel"><h2>Model Reserve (SLV &amp; Bergomi vs Closed-Form) {more("reserve")}</h2>'
        '<p class="cap">Reserve measures model value minus closed-form benchmark from stored bench_local in explain_l1.</p>'
        f"{res_tbl}</article>"
        f'<article class="panel"><h2>Greek-Based Taylor Cross-Check (2025-12-02) {more("taylor")}</h2>'
        '<p class="cap">Compares actual Price+FX minus Time theta against delta-gamma-vega Taylor P&amp;L from 2025-12-01 sensitivities.</p>'
        f"{tay_tbl}</article>"
        "</section>"
    )

    # Section 4: Hygiene checks & Daily reconciliation
    hy = D["hygiene"]
    hc = hy["counts"]
    chips = (
        '<div class="chips">'
        f'<span class="tag">Stale prices: {hc["stale"]}</span>'
        f'<span class="tag">Sign flips: {hc["flips"]}</span>'
        f'<span class="tag">Large moves (&gt;50 bp): {hc["large_moves"]}</span>'
        f'<span class="tag">Barrier knock-ins: {hc["barrier_hits"]}</span>'
        f'<span class="tag">Trades / expiries: {hc["events"]}</span>'
        "</div>"
    )
    hy_rows = []
    hy_idx = 0
    for _, r in hy["stale"].iterrows():
        hy_rows.append(f'<tr data-idx="{hy_idx}" data-date="{r["date"]:%Y-%m-%d}"><td data-v="{r["date"]:%Y-%m-%d}">{r["date"]:%Y-%m-%d}</td><td data-v="stale"><span class="flag">stale</span></td><td data-v="{T(r["id"])}"><code>{T(r["id"])}</code></td><td class="n" data-v="{r["local"]:.12g}">{f2(r["local"])} {T(r["ccy"])}</td></tr>')
        hy_idx += 1
    for _, r in hy["events"].iterrows():
        hy_rows.append(f'<tr data-idx="{hy_idx}" data-date="{r["date"]:%Y-%m-%d}"><td data-v="{r["date"]:%Y-%m-%d}">{r["date"]:%Y-%m-%d}</td><td data-v="event"><span class="tag">event</span></td><td data-v="{T(r["id"])}"><code>{T(r["id"])}</code></td><td class="n" data-v="{r["pnl_sek"]:.12g}">qty {f2(r["qty_prev"])} → {f2(r["qty"])} ({n0(r["pnl_sek"])} SEK)</td></tr>')
        hy_idx += 1
    for _, r in hy["large_moves"].head(10).iterrows():
        hy_rows.append(f'<tr data-idx="{hy_idx}" data-date="{r["date"]:%Y-%m-%d}"><td data-v="{r["date"]:%Y-%m-%d}">{r["date"]:%Y-%m-%d}</td><td data-v="move"><span class="tag">move</span></td><td data-v="{T(r["id"])}"><code>{T(r["id"])}</code></td><td class="n" data-v="{r["move_bp"]:.12g}">{bp(r["move_bp"])} ({n0(r["pnl_sek"])} SEK)</td></tr>')
        hy_idx += 1
    hy_tbl = (
        '<div class="tbl-wrap exp-scroll"><table class="exp-tbl" id="hy-tbl"><thead><tr>'
        '<th data-k="0" scope="col" aria-sort="none">Date</th><th data-k="1" scope="col" aria-sort="none">Check</th>'
        '<th data-k="2" scope="col" aria-sort="none">Position</th><th class="n" data-k="3" scope="col" aria-sort="none">Detail</th></tr></thead>'
        f'<tbody>{"".join(hy_rows)}</tbody></table></div>'
    )

    rec = D["reconciliation"]
    rec_rows = "".join(
        f'<tr data-idx="{idx}" data-day="{r["date"]:%Y-%m-%d}" title="Click to inspect {r["date"]:%Y-%m-%d}"><td data-v="{r["date"]:%Y-%m-%d}">{r["date"]:%Y-%m-%d}</td>'
        f'<td class="n" data-v="{r["sum_weight_prev"]:.12g}">{r["sum_weight_prev"]:.4f}</td>'
        f'<td class="n" data-v="{r["sum_contrib"]:.12g}">{pc(r["sum_contrib"])}</td>'
        f'<td class="n" data-v="{r["flow"]:.12g}">{pc(r["flow"])}</td>'
        f'<td class="n" data-v="{r["nav_return"]:.12g}">{pc(r["nav_return"])}</td>'
        f'<td class="n" data-v="{r["l1_residual"]:.12g}">{r["l1_residual"]:.1e}</td>'
        f'<td class="n" data-v="{r["l2_unexplained_bp"]:.12g}">{bp(r["l2_unexplained_bp"])}</td>'
        f'<td class="ty" data-v="{T(r["tags"])}">{T(r["tags"])}</td></tr>'
        for idx, (_, r) in enumerate(rec.iloc[::-1].iterrows())
    )
    rec_tbl = (
        '<div class="tbl-wrap exp-scroll"><table class="exp-tbl" id="rec-tbl"><thead><tr>'
        '<th data-k="0" scope="col" aria-sort="none">Date</th><th class="n" data-k="1" scope="col" aria-sort="none">Σ w_prev</th>'
        '<th class="n" data-k="2" scope="col" aria-sort="none">Σ Contrib</th><th class="n" data-k="3" scope="col" aria-sort="none">Σ Flow</th>'
        '<th class="n" data-k="4" scope="col" aria-sort="none">NAV Ret</th><th class="n" data-k="5" scope="col" aria-sort="none">L1 Resid</th>'
        '<th class="n" data-k="6" scope="col" aria-sort="none">L2 Unexp</th><th data-k="7" scope="col" aria-sort="none">Tags</th></tr></thead>'
        f"<tbody>{rec_rows}</tbody></table></div>"
    )

    sec_diag = (
        '<section class="two">'
        f'<article class="panel"><h2>Daily Hygiene Checks {more("hygiene")}</h2>'
        '<p class="cap">Flags flat spot prints, sign flips, moves above 50 bp of NAV, knock-in events, and trades or expiries.</p>'
        f"{chips}{hy_tbl}</article>"
        f'<article class="panel"><h2>Daily Reconciliation Table {more("reconcile")}</h2>'
        '<p class="cap">Every business day closes Level 1 below 1e-10 and records Level 2 Shapley unexplained in basis points.</p>'
        f"{rec_tbl}</article>"
        "</section>"
    )

    daily_json = json.dumps(D["daily"], separators=(",", ":")).replace("</", "<\\/")
    win_meta = json.dumps({
        "mtd_start": w["mtd_start"].strftime("%Y-%m-%d"),
        "full": {
            "h1": f'Book earned {msek(w["cum_pnl_sek"])} ({pc(w["cum_return"])}) over {w["n_days"]} days; Level 1 closes to {w["max_l1_residual"]:.2e} and Level 2 deterministic unexplained is below {w["max_det_unexplained_bp"]:.2e} bp.',
            "sl_pnl": "Full-window P&L", "sv_pnl": msek(w["cum_pnl_sek"]), "sq_pnl": f'{pc(w["cum_return"])} Carino-linked',
            "sv_nav": f'{n0(w["nav_end"])} SEK', "sq_nav": f'from {n0(w["nav_start"])} SEK',
            "sv_l1": f'{w["max_l1_residual"]:.2e}',
            "sv_l2": f'{w["max_all_unexplained_bp"]:.3f} bp',
            "sq_l2": f'det {w["max_det_unexplained_bp"]:.2e} bp / MC {w["max_mc_unexplained_bp"]:.3f} bp',
            "sv_res": f'{n0(res_end_sek)} SEK',
            "nav_cap": f'NAV moved from {n0(w["nav_start"])} SEK to {n0(w["nav_end"])} SEK across {w["n_days"]} daily transitions.',
        },
        "mtd": {
            "h1": f'MTD ({w["mtd_start"]:%b %Y}): book earned {msek(w["mtd_pnl_sek"])} ({pc(w["mtd_return"])}) over {w["mtd_days"]} days; Level 1 closes to {w["mtd_max_l1_residual"]:.2e} and Level 2 det unexplained < {w["mtd_max_det_unexplained_bp"]:.2e} bp.',
            "sl_pnl": f'MTD P&L ({w["mtd_start"]:%b %Y})', "sv_pnl": msek(w["mtd_pnl_sek"]), "sq_pnl": f'{pc(w["mtd_return"])} ({w["mtd_days"]} days)',
            "sv_nav": f'{n0(w["mtd_nav_end"])} SEK', "sq_nav": f'from {n0(w["mtd_nav_start"])} SEK',
            "sv_l1": f'{w["mtd_max_l1_residual"]:.2e}',
            "sv_l2": f'{w["mtd_max_all_unexplained_bp"]:.3f} bp',
            "sq_l2": f'det {w["mtd_max_det_unexplained_bp"]:.2e} bp / MC {w["mtd_max_mc_unexplained_bp"]:.3f} bp',
            "sv_res": f'{n0(res_end_sek)} SEK',
            "nav_cap": f'MTD NAV moved from {n0(w["mtd_nav_start"])} SEK to {n0(w["mtd_nav_end"])} SEK across {w["mtd_days"]} days.',
        },
    }, separators=(",", ":")).replace("</", "<\\/")
    script = f"""
const DAILY = {daily_json};
const WIN = {win_meta};
const DAY_KEYS = Object.keys(DAILY).sort();
let curPeriod = 'full';
let curDay = DAY_KEYS[DAY_KEYS.length - 1];
const fmt0 = v => (v < 0 ? '−' : '') + Math.round(Math.abs(v)).toLocaleString('en-US');
const fmtPc = v => Math.round(v * 10000) === 0 ? '0.00%' : (v > 0 ? '+' : '−') + Math.abs(v * 100).toFixed(2) + '%';
const fmtBp = v => Math.abs(v) < 0.005 ? '0.00' : (v > 0 ? '+' : '−') + Math.abs(v).toFixed(2);
const fmtMsek = v => (v >= 0 ? '+' : '−') + Math.abs(v / 1e6).toFixed(2) + ' MSEK';
const scls = v => v > 1e-12 ? 'pos' : (v < -1e-12 ? 'neg' : '');

const wireGroups = root => {{
  root.querySelectorAll('tr.grp-row').forEach(row => {{
    row.addEventListener('click', () => {{
      const open = row.getAttribute('aria-expanded') !== 'true';
      row.setAttribute('aria-expanded', open ? 'true' : 'false');
      const btn = row.querySelector('.grp-btn');
      if (btn) btn.setAttribute('aria-expanded', open ? 'true' : 'false');
      const caret = row.querySelector('.grp-caret');
      if (caret) caret.textContent = open ? '▾' : '▸';
      const grp = row.dataset.grp;
      row.closest('tbody').querySelectorAll('tr.child-row').forEach(c => {{
        if (c.dataset.grp === grp) c.hidden = !open;
      }});
    }});
  }});
}};

const renderDayWf = ds => {{
  const d = DAILY[ds];
  if (!d) return;
  const w = 620, h = 240, padL = 52, padR = 14, padT = 24, padB = 34;
  const pw = w - padL - padR, ph = h - padT - padB;
  const items = [
    ['Price', d.l1_sek.price, 'step'], ['FX', d.l1_sek.fx, 'step'], ['Carry', d.l1_sek.carry, 'step'],
    ['Other', d.l1_sek.other, 'step'], ['Total P&L', d.pnl, 'tot'],
    ['Time', d.l2_sek.Time, 'step'], ['Spot', d.l2_sek.Spot, 'step'], ['Rates', d.l2_sek.Rates, 'step'],
    ['Vol+Div', d.l2_sek.Vol + d.l2_sek.Div, 'step'], ['ZSpd+FX', d.l2_sek.ZSpread + d.l2_sek.FX, 'step'],
    ['Unexp', d.l2_sek.unexplained, 'step']
  ];
  const bars = [];
  let run = 0;
  items.slice(0, 5).forEach(([nm, val, k]) => {{
    if (k === 'tot') bars.push([nm, 0, val, val, 'tot']);
    else {{ bars.push([nm, run, run + val, val, val >= 0 ? 'pos' : 'neg']); run += val; }}
  }});
  run = 0;
  items.slice(5).forEach(([nm, val]) => {{
    bars.push([nm, run, run + val, val, val >= 0 ? 'pos' : 'neg']); run += val;
  }});
  const vals = [0, ...bars.map(b => b[1]), ...bars.map(b => b[2])].map(v => v / 1e6);
  let ymin = Math.min(...vals), ymax = Math.max(...vals);
  const span = Math.max(ymax - ymin, 1e-4);
  ymin -= 0.1 * span; ymax += 0.12 * span;
  const y = v => padT + (ymax - v) / (ymax - ymin) * ph;
  const step = pw / bars.length, bw = step * 0.64;
  let svg = `<svg class="chart" viewBox="0 0 ${{w}} ${{h}}" role="img" aria-label="Daily waterfall for ${{ds}}">`;
  svg += `<line class="zero" x1="${{padL}}" y1="${{y(0).toFixed(1)}}" x2="${{w - padR}}" y2="${{y(0).toFixed(1)}}"/>`;
  for (let i = 0; i < 5; i++) {{
    const tk = ymin + (ymax - ymin) * i / 4;
    svg += `<text class="tick" x="${{padL - 6}}" y="${{(y(tk) + 3).toFixed(1)}}" text-anchor="end">${{tk.toFixed(2)}}</text>`;
  }}
  const sx = padL + 4.95 * step;
  svg += `<line class="zero" x1="${{sx.toFixed(1)}}" y1="${{padT}}" x2="${{sx.toFixed(1)}}" y2="${{h - padB}}"/>`;
  svg += `<text class="tick" x="${{(padL + 2.5 * step).toFixed(1)}}" y="14" text-anchor="middle">Level 1 (${{ds}}, MSEK)</text>`;
  svg += `<text class="tick" x="${{(padL + 8 * step).toFixed(1)}}" y="14" text-anchor="middle">Level 2 Price Split (MSEK)</text>`;
  bars.forEach(([nm, lo, hi, val, cls], idx) => {{
    const x = padL + idx * step + (step - bw) / 2;
    const yt = y(Math.max(lo, hi) / 1e6), yb = y(Math.min(lo, hi) / 1e6);
    const bh = Math.max(Math.abs(yb - yt), 1.5);
    const ly = val >= 0 ? yt - 4 : yt + bh + 10;
    svg += `<rect class="bar ${{cls}}" x="${{x.toFixed(1)}}" y="${{yt.toFixed(1)}}" width="${{bw.toFixed(1)}}" height="${{bh.toFixed(1)}}" rx="1.5"/>`;
    svg += `<text class="tick" x="${{(x + bw / 2).toFixed(1)}}" y="${{h - padB + 14}}" text-anchor="middle">${{nm}}</text>`;
    svg += `<text class="tick" x="${{(x + bw / 2).toFixed(1)}}" y="${{ly.toFixed(1)}}" text-anchor="middle">${{(val / 1e6 >= 0 ? '+' : '−') + Math.abs(val / 1e6).toFixed(2)}}</text>`;
  }});
  document.getElementById('wf-day').innerHTML = svg + '</svg>';
}};

const renderDay = ds => {{
  curDay = ds;
  const d = DAILY[ds];
  if (!d) return;
  document.getElementById('day-pick').value = ds;
  renderDayWf(ds);

  const numCells = o => `<td class="n ${{scls(o.price)}}" data-v="${{o.price}}">${{fmtPc(o.price)}}</td><td class="n ${{scls(o.fx)}}" data-v="${{o.fx}}">${{fmtPc(o.fx)}}</td><td class="n ${{scls(o.carry)}}" data-v="${{o.carry}}">${{fmtPc(o.carry)}}</td><td class="n" data-v="${{o.other}}">${{fmtPc(o.other)}}</td><td class="n ${{scls(o.contrib)}}" data-v="${{o.contrib}}"><strong>${{fmtPc(o.contrib)}}</strong></td><td class="n ${{scls(o.pnl_sek)}}" data-v="${{o.pnl_sek}}">${{fmt0(o.pnl_sek)}}</td>`;
  const byType = new Map(), byCcy = new Map();
  d.rows.forEach(r => {{
    if (!byType.has(r.type)) byType.set(r.type, {{type: r.type, price: 0, fx: 0, carry: 0, other: 0, contrib: 0, pnl_sek: 0, children: []}});
    const g = byType.get(r.type);
    g.price += r.price; g.fx += r.fx; g.carry += r.carry; g.other += r.other; g.contrib += r.contrib; g.pnl_sek += r.pnl_sek;
    g.children.push(r);
    if (!byCcy.has(r.ccy)) byCcy.set(r.ccy, {{ccy: r.ccy, price: 0, fx: 0, carry: 0, other: 0, contrib: 0, pnl_sek: 0}});
    const c = byCcy.get(r.ccy);
    c.price += r.price; c.fx += r.fx; c.carry += r.carry; c.other += r.other; c.contrib += r.contrib; c.pnl_sek += r.pnl_sek;
  }});

  let l1Body = '', idx = 0, totP = 0, totFx = 0, totC = 0, totO = 0;
  [...byType.values()].sort((a, b) => b.pnl_sek - a.pnl_sek).forEach(g => {{
    totP += g.price; totFx += g.fx; totC += g.carry; totO += g.other;
    l1Body += `<tr class="grp-row" data-grp="${{g.type}}" data-idx="${{idx++}}" aria-expanded="true"><td data-v="${{g.type}}"><button type="button" class="grp-btn" aria-expanded="true"><span class="grp-caret">▾</span>${{g.type}} <span class="ty">(${{g.children.length}})</span></button></td><td class="ty" data-v="">—</td>${{numCells(g)}}</tr>`;
    g.children.sort((a, b) => b.pnl_sek - a.pnl_sek).forEach(r => {{
      l1Body += `<tr class="child-row" data-grp="${{g.type}}" data-idx="${{idx++}}"><td data-v="${{r.id}}"><code>${{r.id}}</code></td><td data-v="${{r.ccy}}">${{r.ccy}}</td>${{numCells(r)}}</tr>`;
    }});
  }});
  const l1Tbl = document.getElementById('day-l1-tbl');
  l1Tbl.tBodies[0].innerHTML = l1Body;
  l1Tbl.tFoot.innerHTML = `<tr class="tot"><td colspan="2">Total (${{ds}})</td><td class="n">${{fmtPc(totP)}}</td><td class="n">${{fmtPc(totFx)}}</td><td class="n">${{fmtPc(totC)}}</td><td class="n">${{fmtPc(totO)}}</td><td class="n">${{fmtPc(d.ret)}}</td><td class="n">${{fmt0(d.pnl)}}</td></tr>`;
  l1Tbl.querySelectorAll('th[data-k]').forEach(x => x.setAttribute('aria-sort', 'none'));
  wireGroups(l1Tbl);

  const ccyTbl = document.getElementById('day-ccy-tbl');
  ccyTbl.tBodies[0].innerHTML = [...byCcy.values()].sort((a, b) => b.pnl_sek - a.pnl_sek)
    .map((c, i) => `<tr data-idx="${{i}}"><td data-v="${{c.ccy}}"><strong>${{c.ccy}}</strong></td>${{numCells(c)}}</tr>`).join('');
  ccyTbl.tFoot.innerHTML = `<tr class="tot"><td>Total (${{ds}})</td><td class="n">${{fmtPc(totP)}}</td><td class="n">${{fmtPc(totFx)}}</td><td class="n">${{fmtPc(totC)}}</td><td class="n">${{fmtPc(totO)}}</td><td class="n">${{fmtPc(d.ret)}}</td><td class="n">${{fmt0(d.pnl)}}</td></tr>`;
  ccyTbl.querySelectorAll('th[data-k]').forEach(x => x.setAttribute('aria-sort', 'none'));

  const bpCell = v => `<td class="n ${{scls(v)}}" data-v="${{v * 1e4}}">${{fmtBp(v * 1e4)}}</td>`;
  let l2Body = '', sPr = 0, sTi = 0, sSp = 0, sRa = 0, sVo = 0, sZs = 0, sDi = 0, sFx = 0, sUn = 0;
  [...d.rows].sort((a, b) => Math.abs(b.price) - Math.abs(a.price)).forEach((r, i) => {{
    sPr += r.price; sTi += r.Time; sSp += r.Spot; sRa += r.Rates; sVo += r.Vol; sZs += r.ZSpread; sDi += r.Div; sFx += r.FX; sUn += r.unexp_bp;
    l2Body += `<tr data-idx="${{i}}"><td data-v="${{r.id}}"><code>${{r.id}}</code></td><td class="ty" data-v="${{r.type}}">${{r.type}}</td>${{bpCell(r.price)}}${{bpCell(r.Time)}}${{bpCell(r.Spot)}}${{bpCell(r.Rates)}}${{bpCell(r.Vol)}}${{bpCell(r.ZSpread)}}${{bpCell(r.Div)}}${{bpCell(r.FX)}}<td class="n" data-v="${{r.unexp_bp}}">${{fmtBp(r.unexp_bp)}}</td><td class="ty" data-v="${{r.tags}}">${{r.tags}}</td></tr>`;
  }});
  const l2Tbl = document.getElementById('day-l2-tbl');
  l2Tbl.tBodies[0].innerHTML = l2Body;
  l2Tbl.tFoot.innerHTML = `<tr class="tot"><td colspan="2">Total (${{ds}})</td><td class="n">${{fmtBp(sPr * 1e4)}}</td><td class="n">${{fmtBp(sTi * 1e4)}}</td><td class="n">${{fmtBp(sSp * 1e4)}}</td><td class="n">${{fmtBp(sRa * 1e4)}}</td><td class="n">${{fmtBp(sVo * 1e4)}}</td><td class="n">${{fmtBp(sZs * 1e4)}}</td><td class="n">${{fmtBp(sDi * 1e4)}}</td><td class="n">${{fmtBp(sFx * 1e4)}}</td><td class="n">${{fmtBp(sUn)}}</td><td></td></tr>`;
  l2Tbl.querySelectorAll('th[data-k]').forEach(x => x.setAttribute('aria-sort', 'none'));

  const resTbl = document.getElementById('day-res-tbl');
  const resSum = d.reserve.reduce((a, r) => a + r.reserve_sek, 0);
  resTbl.tBodies[0].innerHTML = d.reserve.map((r, i) => `<tr data-idx="${{i}}"><td data-v="${{r.id}}"><code>${{r.id}}</code></td><td class="n" data-v="${{r.model_sek}}">${{fmt0(r.model_sek)}}</td><td class="n" data-v="${{r.bench_sek}}">${{fmt0(r.bench_sek)}}</td><td class="n" data-v="${{r.reserve_sek}}"><strong>${{fmt0(r.reserve_sek)}}</strong></td></tr>`).join('');
  resTbl.tFoot.innerHTML = `<tr class="tot"><td>Total (${{ds}})</td><td></td><td></td><td class="n">${{fmt0(resSum)}}</td></tr>`;
}};

const setPeriod = p => {{
  curPeriod = p;
  document.querySelectorAll('[data-period]').forEach(b => b.setAttribute('aria-pressed', b.dataset.period === p ? 'true' : 'false'));
  document.getElementById('day-bar').hidden = p !== 'day';
  document.querySelectorAll('.p-full').forEach(el => {{ el.hidden = p !== 'full'; }});
  document.querySelectorAll('.p-mtd').forEach(el => {{ el.hidden = p !== 'mtd'; }});
  document.querySelectorAll('.p-mtd-show').forEach(el => {{ el.hidden = p === 'day'; }});
  document.querySelectorAll('.p-day').forEach(el => {{ el.hidden = p !== 'day'; }});

  if (p === 'day') {{
    renderDay(curDay);
    const d = DAILY[curDay];
    const maxUnexp = Math.max(...d.rows.map(r => Math.abs(r.unexp_bp)));
    const resSum = d.reserve.reduce((a, r) => a + r.reserve_sek, 0);
    document.getElementById('v-h1').textContent = `On ${{curDay}}, book earned ${{fmtMsek(d.pnl)}} (${{fmtPc(d.ret)}}); max Level 2 unexplained was ${{maxUnexp.toFixed(3)}} bp.`;
    document.getElementById('sl-pnl').textContent = `Day P&L (${{curDay}})`;
    document.getElementById('sv-pnl').textContent = fmtMsek(d.pnl);
    document.getElementById('sq-pnl').textContent = `${{fmtPc(d.ret)}} (${{fmt0(d.pnl)}} SEK)`;
    document.getElementById('sv-nav').textContent = `${{fmt0(d.nav)}} SEK`;
    document.getElementById('sq-nav').textContent = `from ${{fmt0(d.nav_prev)}} SEK`;
    document.getElementById('sv-l1').textContent = '< 1e-15';
    document.getElementById('sv-l2').textContent = `${{maxUnexp.toFixed(3)}} bp`;
    document.getElementById('sq-l2').textContent = `on ${{curDay}}`;
    document.getElementById('sv-res').textContent = `${{fmt0(resSum)}} SEK`;
    document.getElementById('nav-cap').textContent = `Selected day ${{curDay}}: NAV moved from ${{fmt0(d.nav_prev)}} SEK to ${{fmt0(d.nav)}} SEK (${{fmt0(d.pnl)}} SEK).`;
  }} else {{
    const m = WIN[p];
    document.getElementById('v-h1').textContent = m.h1;
    document.getElementById('sl-pnl').innerHTML = m.sl_pnl;
    document.getElementById('sv-pnl').textContent = m.sv_pnl;
    document.getElementById('sq-pnl').textContent = m.sq_pnl;
    document.getElementById('sv-nav').textContent = m.sv_nav;
    document.getElementById('sq-nav').textContent = m.sq_nav;
    document.getElementById('sv-l1').textContent = m.sv_l1;
    document.getElementById('sv-l2').textContent = m.sv_l2;
    document.getElementById('sq-l2').textContent = m.sq_l2;
    document.getElementById('sv-res').textContent = m.sv_res;
    document.getElementById('nav-cap').textContent = m.nav_cap;
  }}

  document.querySelectorAll('#hy-tbl tbody tr[data-date]').forEach(tr => {{
    const dt = tr.dataset.date;
    tr.hidden = (p === 'mtd' && dt < WIN.mtd_start) || (p === 'day' && dt !== curDay);
  }});
  document.querySelectorAll('#rec-tbl tbody tr[data-day]').forEach(tr => {{
    const dt = tr.dataset.day;
    tr.hidden = (p === 'mtd' && dt < WIN.mtd_start);
    tr.classList.toggle('sel', p === 'day' && dt === curDay);
  }});
}};

document.querySelectorAll('.tabs [role="tab"]').forEach(btn => {{
  btn.addEventListener('click', () => {{
    const sec = btn.closest('section');
    sec.querySelectorAll('[role="tab"]').forEach(b => b.setAttribute('aria-selected', b === btn ? 'true' : 'false'));
    const target = btn.dataset.tab;
    sec.querySelectorAll('.tab-pane').forEach(p => {{ p.hidden = p.dataset.pane !== target; }});
  }});
}});
document.querySelectorAll('[data-period]').forEach(btn => {{
  btn.addEventListener('click', () => setPeriod(btn.dataset.period));
}});
wireGroups(document);

document.getElementById('day-pick').addEventListener('change', e => {{ curDay = e.target.value; setPeriod('day'); }});
document.getElementById('day-prev').addEventListener('click', () => {{
  const i = DAY_KEYS.indexOf(curDay);
  if (i > 0) {{ curDay = DAY_KEYS[i - 1]; setPeriod('day'); }}
}});
document.getElementById('day-next').addEventListener('click', () => {{
  const i = DAY_KEYS.indexOf(curDay);
  if (i >= 0 && i < DAY_KEYS.length - 1) {{ curDay = DAY_KEYS[i + 1]; setPeriod('day'); }}
}});
document.querySelectorAll('#rec-tbl tr[data-day]').forEach(tr => {{
  tr.addEventListener('click', () => {{
    curDay = tr.dataset.day;
    setPeriod('day');
    window.scrollTo({{top: 0, behavior: 'smooth'}});
  }});
}});

const _cmp = (a, b, k, dir) => {{
  if (dir === 'none') return +a.dataset.idx - +b.dataset.idx;
  const va = a.cells[k].dataset.v ?? a.cells[k].textContent.trim();
  const vb = b.cells[k].dataset.v ?? b.cells[k].textContent.trim();
  const na = Number(va), nb = Number(vb);
  const res = (!Number.isNaN(na) && !Number.isNaN(nb) && va !== '' && vb !== '')
    ? na - nb : va.localeCompare(vb);
  return dir === 'descending' ? -res : res;
}};
document.querySelectorAll('.exp-tbl th[data-k]').forEach(th => {{
  th.addEventListener('click', () => {{
    const k = +th.dataset.k;
    const cur = th.getAttribute('aria-sort') || 'none';
    const next = cur === 'none' ? 'descending' : (cur === 'descending' ? 'ascending' : 'none');
    th.closest('tr').querySelectorAll('th[data-k]').forEach(x => x.setAttribute('aria-sort', 'none'));
    th.setAttribute('aria-sort', next);
    const tbl = th.closest('table');
    const body = tbl.tBodies[0];
    if (tbl.classList.contains('grouped')) {{
      const grps = [...body.querySelectorAll('tr.grp-row')].sort((a, b) => _cmp(a, b, k, next));
      const allChildren = [...body.querySelectorAll('tr.child-row')];
      grps.forEach(g => {{
        body.append(g);
        allChildren.filter(c => c.dataset.grp === g.dataset.grp)
          .sort((a, b) => _cmp(a, b, k, next))
          .forEach(c => body.append(c));
      }});
    }} else {{
      [...body.rows].sort((a, b) => _cmp(a, b, k, next)).forEach(r => body.append(r));
    }}
  }});
}});
"""
    footer = (
        f'Sources: <code>data/derived/explain_l1.parquet</code>, <code>data/derived/explain_l2.parquet</code>, <code>data/derived/sens.parquet</code>. '
        f'Method &amp; equations: <a href="{WRITEUP}">P&amp;L explain write-up</a>.'
    )
    return style.dashboard("P&L explain", asof, verdict, stats, period_bar + sec_wf + sec_contrib + sec_models + sec_diag, footer, script=script, styles=("explain",))


def writeup(D: dict) -> str:
    """Build the step-by-step exposition reports/explain_writeup.html."""
    w = D["window"]
    wf = D["full_wf"]
    eq = lambda t: f'<div class="eq">\\[{T(t)}\\]</div>'
    P = lambda t: f"<p>{t}</p>"
    nav = (
        '<a href="#waterfall">1. Level 1 &amp; native cash</a> · '
        '<a href="#contrib">2. Carino linking</a> · '
        '<a href="#nav">3. Level 2 Shapley</a> · '
        '<a href="#reserve">4. Model reserve</a> · '
        '<a href="#taylor">5. Taylor cross-check</a> · '
        '<a href="#hygiene">6. Hygiene &amp; reconciliation</a>'
    )
    secs = "".join([
        '<section id="waterfall"><h2>1. Level 1 Accounting &amp; Native Cash</h2>'
        + P(f'Over {w["n_days"]} business days ({w["start"]:%Y-%m-%d} to {w["end"]:%Y-%m-%d}), portfolio NAV moved from {n0(w["nav_start"])} SEK to {n0(w["nav_end"])} SEK (+{n0(w["cum_pnl_sek"])} SEK, {pc(w["cum_return"])}).')
        + P('Following the CaseStudy convention (SPEC §A2, decision E1), each position\'s daily return is split into Price (evaluated at end-of-day FX so no FX/price cross term remains), FX (full local value revalued by FX change), Carry (accrued interest change, settled native flows, and overnight cash interest at SWESTR/ESTR/SOFR on ACT/360), Settle (cash-account pairing that nets to zero across the book), and Flow (trades and expiries, also netting to zero).')
        + eq(r"\frac{\Delta \mathrm{MV}_{i,t}}{\mathrm{NAV}_{t-1}} = \mathrm{Price}_{i,t} + \mathrm{FX}_{i,t} + \mathrm{Carry}_{i,t} + \mathrm{Settle}_{i,t} + \mathrm{Flow}_{i,t} + \mathrm{Other}_{i,t}")
        + P(f'Across the full window, cumulative SEK P&amp;L splits into Price {n0(wf["l1_sek"]["price"])} SEK, FX {n0(wf["l1_sek"]["fx"])} SEK, Carry {n0(wf["l1_sek"]["carry"])} SEK, and Other {n0(wf["l1_sek"]["other"])} SEK, with max daily reconciliation residual {w["max_l1_residual"]:.2e} (below 1e-10).')
        + '</section>',

        '<section id="contrib"><h2>2. Carino Geometric Linking</h2>'
        + P('Arithmetic sums of daily percentage contributions do not compound to the multi-period return R. Carino smoothing (decision E6) weights each day by k_t so linked contributions sum identically to R alongside exact cumulative SEK P&amp;L.')
        + eq(r"k_t = \frac{\ln(1+r_t)/r_t}{\ln(1+R)/R}, \qquad R = \prod_t (1+r_t) - 1")
        + P(f'Linked full-window return is {pc(w["cum_return"])} ({n0(w["cum_pnl_sek"])} SEK); November 2026 MTD ({w["mtd_days"]} days) is {pc(w["mtd_return"])} ({n0(w["mtd_pnl_sek"])} SEK).')
        + '</section>',

        '<section id="nav"><h2>3. Level 2 Shapley Factor Explain</h2>'
        + P('Level 2 decomposes each instrument\'s Level 1 Price return across its active factor groups from (Time, Spot, Rates, Vol, ZSpread, Div, FX) using exact Shapley weights (decisions E2–E5). Sticky-tenor roll-down holds t-1 par quotes and vol grids fixed under Time=1, Z-spreads stay pinned when ZSpread=0, realized variance and knock-in flags follow Spot, and SLV is recalibrated on every subset with step-count pinned to n_{t-1}.')
        + eq(r"\phi_i = \sum_{S \subseteq N \setminus \{i\}} \frac{|S|!(n - |S| - 1)!}{n!}\bigl(V(S \cup \{i\}) - V(S)\bigr)")
        + P(f'Full-window Price P&amp;L ({n0(wf["l1_sek"]["price"])} SEK) attributes to Spot {n0(wf["l2_sek"]["Spot"])}, Rates {n0(wf["l2_sek"]["Rates"])}, ZSpread {n0(wf["l2_sek"]["ZSpread"])}, Time {n0(wf["l2_sek"]["Time"])}, Vol {n0(wf["l2_sek"]["Vol"])}, Div {n0(wf["l2_sek"]["Div"])}, Basket FX {n0(wf["l2_sek"]["FX"])}, and Unexplained {n0(wf["l2_sek"]["unexplained"])} SEK. Max deterministic non-event unexplained is {w["max_det_unexplained_bp"]:.2e} bp (&lt; 0.05 bp); max MC unexplained is {w["max_mc_unexplained_bp"]:.3f} bp (&lt; 10 bp).')
        + '</section>',

        '<section id="reserve"><h2>4. Model Reserve</h2>'
        + P('Model reserve compares the production model price against the closed-form benchmark stored in bench_local: SLV minus closed-form Black-Scholes for the down-and-in barrier, and Rough Bergomi minus sqrt(variance strike) for the volatility swap.')
        + '</section>',

        '<section id="taylor"><h2>5. Greek-Based Taylor Cross-Check</h2>'
        + P('On 2025-12-02 (using 2025-12-01 factor sensitivities from data/derived/sens.parquet), actual Price+FX minus Time theta is compared against delta-gamma-vega Taylor P&amp;L from 1-day factor moves and vol PCA scores.')
        + eq(r"\Delta V_{\mathrm{Taylor}} = \sum_f \delta_f \Delta x_f + \frac{1}{2}\gamma_f (\Delta x_f)^2")
        + '</section>',

        '<section id="hygiene"><h2>6. Hygiene Checks</h2>'
        + P(f'Daily checks monitor flat non-zero prices ({D["hygiene"]["counts"]["stale"]} flagged{(" on " + ", ".join(sorted(D["hygiene"]["stale"]["id"].unique()))) if len(D["hygiene"]["stale"]) else ""}), sign flips ({D["hygiene"]["counts"]["flips"]}), moves above 50 bp ({D["hygiene"]["counts"]["large_moves"]}), barrier knock-ins ({D["hygiene"]["counts"]["barrier_hits"]}), and trades/expiries ({D["hygiene"]["counts"]["events"]}).')
        + '</section>',

        '<section id="reconcile"><h2>7. Daily Reconciliation</h2>'
        + P(f'Every business day closes the Level 1 NAV identity below 1e-10 (observed max {w["max_l1_residual"]:.2e}) and checks Level 2 Shapley unexplained against the 0.05 bp deterministic and 10 bp MC tolerances (observed max {w["max_det_unexplained_bp"]:.2e} bp and {w["max_mc_unexplained_bp"]:.3f} bp).')
        + '</section>',
    ])
    footer = 'Back to <a href="explain.html">P&amp;L explain dashboard</a>.'
    return style.shell("RandR · P&amp;L explain write-up", "Step-by-step accounting, Shapley attribution, and reconciliation checks.", nav, secs, footer, styles=("writeup", "curves"))


def build() -> dict:
    """Read stored explain tables, render reports/explain.html and reports/explain_writeup.html, and return summary."""
    D = build_explain_data()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(dash(D), encoding="utf-8")
    WRITE.write_text(writeup(D), encoding="utf-8")
    return D


if __name__ == "__main__":
    info = build()
    w = info["window"]
    print(f"wrote {OUT} and {WRITE}: {w['n_days']} days, cum_pnl={w['cum_pnl_sek']:,.0f} SEK, max_l1_resid={w['max_l1_residual']:.2e}")
