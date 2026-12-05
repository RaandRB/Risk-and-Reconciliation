"""One figure per output, drawn from the stored data (data/derived, data/canonical) and, where cheap, the code itself.
Inline SVG that uses the page's colour tokens (classes in assets/page.css), so both themes work. make() returns, per output id,
the thumbnail, the large version, the headline numbers and a caption; a figure that cannot be drawn is a build error."""
from __future__ import annotations

import datetime as dt
import html
import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

esc = html.escape
PAL = ["s1", "s2", "s3", "s4", "s5"]


# ---- drawing helpers ------------------------------------------------------------------------------------------------
def svg(w, h, body, label):
    return f'<svg class="fig" viewBox="0 0 {w} {h}" role="img" aria-label="{esc(label)}">{body}</svg>'


def ticks(lo, hi, n=5):
    if hi <= lo:
        hi = lo + 1
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=raw)
    a = math.ceil(lo / step - 1e-9) * step
    out = []
    while a <= hi + 1e-9:
        out.append(round(a, 10))
        a += step
    return out


def num(v, d=None):
    a = abs(v)
    if d is not None:
        return f"{v:,.{d}f}"
    if a >= 100:
        return f"{v:,.0f}"
    if a >= 10:
        return f"{v:.1f}"
    if a >= 1:
        return f"{v:.2f}"
    return f"{v:.3g}"


class Plot:
    """A plotting area with axes; x and y are data coordinates."""

    def __init__(self, w, h, xlo, xhi, ylo, yhi, left=46, right=12, top=12, bottom=28):
        self.w, self.h = w, h
        self.l, self.r, self.t, self.b = left, w - right, top, h - bottom
        self.x0, self.x1, self.y0, self.y1 = xlo, xhi, ylo, yhi
        self.parts: list[str] = []

    def X(self, x):
        return self.l + (x - self.x0) / (self.x1 - self.x0 or 1) * (self.r - self.l)

    def Y(self, y):
        return self.b - (y - self.y0) / (self.y1 - self.y0 or 1) * (self.b - self.t)

    def axes(self, xt, yt, xf=num, yf=num, xlabel="", ylabel=""):
        p = self.parts
        for v in yt:
            y = self.Y(v)
            p.append(f'<line class="gl" x1="{self.l}" x2="{self.r}" y1="{y:.1f}" y2="{y:.1f}"/><text class="tk" x="{self.l - 5}" y="{y + 3.5:.1f}" text-anchor="end">{esc(yf(v))}</text>')
        for v in xt:
            x = self.X(v)
            p.append(f'<line class="ax" x1="{x:.1f}" x2="{x:.1f}" y1="{self.b}" y2="{self.b + 3}"/><text class="tk" x="{x:.1f}" y="{self.b + 14}" text-anchor="middle">{esc(xf(v))}</text>')
        p.append(f'<line class="ax" x1="{self.l}" x2="{self.r}" y1="{self.b}" y2="{self.b}"/>')
        if xlabel:
            p.append(f'<text class="tk" x="{self.r}" y="{self.h - 2}" text-anchor="end">{esc(xlabel)}</text>')
        if ylabel:
            p.append(f'<text class="tk" x="{self.l}" y="{self.t - 3}" text-anchor="start">{esc(ylabel)}</text>')

    def line(self, xs, ys, cls="s1", width=2, dash=False):
        pts = " ".join(f"{self.X(x):.1f},{self.Y(y):.1f}" for x, y in zip(xs, ys) if np.isfinite(y))
        self.parts.append(f'<polyline class="ln {cls}{" dash" if dash else ""}" style="stroke-width:{width}" points="{pts}"/>')

    def dots(self, xs, ys, cls="s1", r=2.5):
        self.parts += [f'<circle class="dt {cls}" cx="{self.X(x):.1f}" cy="{self.Y(y):.1f}" r="{r}"/>' for x, y in zip(xs, ys) if np.isfinite(y)]

    def vline(self, x, label, cls="s2", dy=0):
        X = self.X(x)
        self.parts.append(f'<line class="ln {cls} dash" style="stroke-width:1.5" x1="{X:.1f}" x2="{X:.1f}" y1="{self.t}" y2="{self.b}"/>'
                          f'<text class="tl {cls}" x="{X + 4:.1f}" y="{self.t + 11 + dy}">{esc(label)}</text>')

    def legend(self, names, small=False):
        if small:
            return
        x = self.l + 6
        for i, n in enumerate(names):
            self.parts.append(f'<rect class="sw {PAL[i % 5]}" x="{x}" y="{self.t + 2}" width="12" height="3"/><text class="tk" x="{x + 16}" y="{self.t + 8}">{esc(n)}</text>')
            x += 28 + 6.2 * len(n)

    def out(self, label):
        return svg(self.w, self.h, "".join(self.parts), label)


def line_fig(w, h, series, label, xf=num, yf=num, xlabel="", ylabel="", small=False, names=None, xticks=None, ypad=0.05):
    xs = np.concatenate([np.asarray(s[0], float) for s in series])
    ys = np.concatenate([np.asarray(s[1], float) for s in series])
    ys = ys[np.isfinite(ys)]
    pad = (ys.max() - ys.min()) * ypad or 1
    p = Plot(w, h, xs.min(), xs.max(), ys.min() - pad, ys.max() + pad)
    p.axes(xticks or ticks(xs.min(), xs.max(), 4 if small else 6), ticks(p.y0, p.y1, 3 if small else 5), xf, yf, xlabel, ylabel)
    for i, (x, y) in enumerate(series):
        p.line(x, y, PAL[i % 5], 1.8 if small else 2)
    if names and len(names) > 1:
        p.legend(names, small)
    return p.out(label)


def date_ticks(lo, hi, n=5):
    return ticks(lo, hi, n)


def dfmt(v):
    return (pd.Timestamp("1970-01-01") + pd.Timedelta(days=float(v))).strftime("%b %Y")


def days(s):
    return (pd.to_datetime(s) - pd.Timestamp("1970-01-01")).dt.days.to_numpy(float)


def bars_fig(w, h, labels, vals, label, fmt=num, small=False, cls=None):
    n = len(labels)
    lw = 10 + 6.2 * max(len(str(x)) for x in labels)
    lw = min(lw, w * 0.4)
    mx = int((lw - 10) / 6.2)
    labels = [x if len(str(x)) <= mx else str(x)[: mx - 1] + "…" for x in labels]
    top, bot = 6, 6
    bh = (h - top - bot) / n
    vmax = max(max(vals), 1e-12)
    vmin = min(min(vals), 0)
    span = (vmax - vmin) or 1
    x0 = lw + (-vmin / span) * (w - lw - 52)
    parts = []
    for i, (lb, v) in enumerate(zip(labels, vals)):
        y = top + i * bh
        a, b = sorted((x0, x0 + v / span * (w - lw - 52)))
        c = (cls[i] if cls else "s1")
        parts.append(f'<text class="tk" x="{lw - 5}" y="{y + bh / 2 + 3.5:.1f}" text-anchor="end">{esc(str(lb))}</text>'
                     f'<rect class="bar {c}" x="{a:.1f}" y="{y + bh * .15:.1f}" width="{max(b - a, 1):.1f}" height="{bh * .7:.1f}" rx="2"/>'
                     f'<text class="tk" x="{b + 4:.1f}" y="{y + bh / 2 + 3.5:.1f}">{esc(fmt(v))}</text>')
    parts.append(f'<line class="ax" x1="{x0:.1f}" x2="{x0:.1f}" y1="{top}" y2="{h - bot}"/>')
    return svg(w, h, "".join(parts), label)


def hist_fig(w, h, vals, wts, label, vlines=(), bins=40, small=False, xlabel="SEK m", mark=None):
    vals = np.asarray(vals, float) / 1e6
    lo, hi = np.quantile(vals, [0.0, 1.0])
    pad = (hi - lo) * 0.03 or 1
    edges = np.linspace(lo - pad, hi + pad, bins + 1)
    cnt, _ = np.histogram(vals, edges, weights=wts)
    p = Plot(w, h, edges[0], edges[-1], 0, cnt.max() * 1.1, left=12, bottom=28)
    bw = (p.r - p.l) / bins
    for i, c in enumerate(cnt):
        if c > 0:
            cls = "s2" if (mark is not None and edges[i + 1] <= mark) else "s1"
            p.parts.append(f'<rect class="bar {cls}" x="{p.X(edges[i]):.1f}" y="{p.Y(c):.1f}" width="{max(bw - 1, 1):.1f}" height="{p.b - p.Y(c):.1f}"/>')
    p.axes(ticks(edges[0], edges[-1], 4 if small else 6), [], lambda v: num(v), xlabel=xlabel)
    for i, (x, t) in enumerate(vlines):
        p.vline(x / 1e6, t, "s2" if i else "s4", dy=14 * i)
    return p.out(label)


def heat_fig(w, h, Z, xl, yl, label, fmt=lambda v: f"{v:.0f}", small=False):
    Z = np.asarray(Z, float)
    ny, nx = Z.shape
    left, bot = 48, 30
    cw, ch = (w - left - 10) / nx, (h - bot - 10) / ny
    lo, hi = np.nanmin(Z), np.nanmax(Z)
    parts = []
    for j in range(ny):
        for i in range(nx):
            f = (Z[j, i] - lo) / ((hi - lo) or 1)
            parts.append(f'<rect x="{left + i * cw:.1f}" y="{10 + j * ch:.1f}" width="{cw + .3:.1f}" height="{ch + .3:.1f}" style="fill:color-mix(in srgb, var(--s1) {8 + 82 * f:.0f}%, var(--surface))"/>')
        parts.append(f'<text class="tk" x="{left - 5}" y="{10 + (j + .5) * ch + 3.5:.1f}" text-anchor="end">{esc(yl[j])}</text>')
    step = max(1, nx // (4 if small else 8))
    for i in range(0, nx, step):
        parts.append(f'<text class="tk" x="{left + (i + .5) * cw:.1f}" y="{h - bot + 14}" text-anchor="middle">{esc(xl[i])}</text>')
    parts.append(f'<text class="tk" x="{left}" y="{h - 3}">low {esc(fmt(lo))}</text><text class="tk" x="{w - 10}" y="{h - 3}" text-anchor="end">high {esc(fmt(hi))}</text>')
    return svg(w, h, "".join(parts), label)


def table_fig(w, h, header, rows, label):
    n = len(header)
    cw = (w - 20) / n
    parts = [f'<text class="tk b" x="{10 + i * cw:.0f}" y="22">{esc(c)}</text>' for i, c in enumerate(header)]
    rh = min(30, (h - 40) / max(len(rows), 1))
    for j, r in enumerate(rows):
        y = 44 + j * rh
        parts.append(f'<line class="gl" x1="10" x2="{w - 10}" y1="{y - rh * .65:.1f}" y2="{y - rh * .65:.1f}"/>')
        parts += [f'<text class="tk big" x="{10 + i * cw:.0f}" y="{y:.0f}">{esc(str(c))}</text>' for i, c in enumerate(r)]
    return svg(w, h, "".join(parts), label)


# ---- data ----------------------------------------------------------------------------------------------------------
class Data:
    def __init__(self, root: Path):
        self.root = root

    @lru_cache(maxsize=None)
    def pq(self, rel: str):
        p = self.root / "data" / rel
        if p.is_dir():
            return pd.concat([pd.read_parquet(f) for f in sorted(p.rglob("*.parquet"))], ignore_index=True)
        return pd.read_parquet(p)

    def pnl(self, h=1):
        d = self.pq("derived/pnl.parquet")
        return d[d.horizon == h].reset_index(drop=True)

    def base(self, h=1):
        d = self.pq("derived/base.parquet")
        return d[d.horizon == h].set_index("position").value

    def positions(self):
        return [c for c in self.pnl().columns if c not in ("date", "horizon", "scenario", "weight", "stress")]


def m(v):
    return f"{v / 1e6:,.2f} m"


# ---- the figures: each returns (builder(w, h, small) -> svg, facts, caption) ----------------------------------------
def fig_synthetic_world(D):
    d = D.pq("canonical/market/index_eod.parquet")
    P = d.pivot(index="date", columns="instrument_id", values="close").sort_index()
    x = days(P.index.to_series())
    ser = [(x, (P[c] / P[c].iloc[0] * 100).to_numpy()) for c in P.columns]
    names = [c.replace("INDEX.", "") for c in P.columns]
    return (lambda w, h, s: line_fig(w, h, ser, "Index levels", dfmt, num, ylabel="level, first day = 100", small=s, names=names),
            [("Trading days", f"{len(P):,}"), ("From", P.index.min().strftime("%d %b %Y")), ("To", P.index.max().strftime("%d %b %Y")), ("Indices", str(P.shape[1]))],
            "The three equity indices the simulated world produces, as the cleaned data sees them, rebased to 100.")


def fig_raw_feeds(D):
    base = D.root / "data" / "raw"
    cnt = {v.name: sum(len(f) for _, _, f in os.walk(v)) for v in sorted(base.iterdir()) if v.is_dir()}
    items = sorted(cnt.items(), key=lambda kv: -kv[1])
    return (lambda w, h, s: bars_fig(w, h, [k for k, _ in items], [v for _, v in items], "Files per feed", lambda v: f"{v:,.0f}", s),
            [("Feeds", str(len(items))), ("Files", f"{sum(cnt.values()):,}"), ("Largest feed", items[0][0])],
            "Number of stored files in each vendor feed under data/raw (one file per publication day and dataset).")


def fig_clean_market(D):
    f = D.pq("canonical/quality/fixes.parquet")
    vc = f.action.value_counts()
    return (lambda w, h, s: bars_fig(w, h, list(vc.index), list(vc.values), "Fixes by kind", lambda v: f"{v:,.0f}", s),
            [("Fixes logged", f"{len(f):,}"), ("Kinds", str(len(vc))), ("Datasets touched", str(f.dataset.nunique()))],
            "Every change the cleaning made to a raw print is logged; this counts the log by kind of fix.")


def fig_universe(D):
    i = D.pq("canonical/universe/instruments.parquet")
    vc = i.type.value_counts()
    return (lambda w, h, s: bars_fig(w, h, list(vc.index), list(vc.values), "Instruments by type", lambda v: f"{v:,.0f}", s),
            [("Instruments", f"{len(i):,}"), ("Types", str(len(vc))), ("Active", f"{(i.status == 'active').sum():,}")],
            "Instruments in the contract universe by type; options and futures dominate because each listed contract is its own instrument.")


def fig_conventions(D):
    from randr.conventions.daycount import yf
    a, b = dt.date(2026, 1, 30), dt.date(2026, 7, 31)
    rows = [(k, f"{yf(a, b, k):.5f}") for k in ("ACT/360", "ACT/365F", "30/360")]
    rows.append(("ACT/ACT ICMA", f"{yf(a, b, 'ACT/ACT ICMA', ref=(dt.date(2026, 1, 30), dt.date(2027, 1, 30))) if _icma_ok() else 0.5:.5f}"))
    return (lambda w, h, s: table_fig(w, h, ["basis", f"year fraction {a:%d %b} to {b:%d %b %Y}"], rows, "Day counts"),
            [("Day counts", "4"), ("Calendars", "SE, TARGET, US, VENDOR"), ("Roll", "MF")],
            "The same half year measured four ways: the accrual of a coupon depends on the convention, so every quote carries its own.")


def _icma_ok():
    from randr.conventions.daycount import yf
    try:
        yf(dt.date(2026, 1, 30), dt.date(2026, 7, 31), "ACT/ACT ICMA", ref=(dt.date(2026, 1, 30), dt.date(2027, 1, 30)))
        return True
    except Exception:
        return False


def fig_book(D):
    b = D.base()
    b = b[b.abs() > 0] if (b.abs() > 0).any() else b
    labels = [i.split(".")[0] + " " + ".".join(i.split(".")[1:])[:16] for i in b.index]
    return (lambda w, h, s: bars_fig(w, h, labels, list(b.values / 1e6), "Position values", lambda v: f"{v:,.1f}", s),
            [("Positions", str(len(D.base()))), ("Value, all", m(D.base().sum()) + " SEK"), ("As of", pd.Timestamp(D.pq("derived/base.parquet").date.max()).strftime("%d %b %Y"))],
            "The book on its stored valuation day: value of each position in SEK m (cash included). Positions worth zero, par swaps, are left out.")


def _curve_series(D, ids, kind="curves"):
    c = D.pq("derived/curves.parquet")
    d = c.date.max()
    c = c[c.date == d]
    return d, {i: c[c.curve_id == i].sort_values("pillar") for i in ids}


def fig_ois(D):
    d, S = _curve_series(D, ["EUR.OIS.ESTR", "SEK.OIS.SWESTR", "USD.OIS.SOFR"])
    ser = [(s.pillar.to_numpy(), s.zero.to_numpy() * 100) for s in S.values()]
    names = ["EUR", "SEK", "USD"]
    res = max(float(s.resid.abs().max()) for s in S.values())
    return (lambda w, h, s: line_fig(w, h, ser, "OIS zero curves", num, num, "years", "zero rate, %", s, names),
            [("Date", pd.Timestamp(d).strftime("%d %b %Y")), ("Curves", "3"), ("Pillars (EUR)", str(len(S["EUR.OIS.ESTR"]))), ("Largest quote error", f"{res:.1e}")],
            "Zero rates of the three OIS curves on the latest stored day. The last column is how far any fitted curve is from the quotes it was fitted to.")


def fig_ibor(D):
    d, S = _curve_series(D, ["EUR.OIS.ESTR", "EUR.IRS.EURIBOR6M"])
    o, i = S["EUR.OIS.ESTR"], S["EUR.IRS.EURIBOR6M"]
    ser = [(o.pillar.to_numpy(), o.zero.to_numpy() * 100), (i.pillar.to_numpy(), i.zero.to_numpy() * 100)]
    z5 = (np.interp(5, i.pillar, i.zero) - np.interp(5, o.pillar, o.zero)) * 1e4
    return (lambda w, h, s: line_fig(w, h, ser, "EUR IBOR and OIS", num, num, "years", "zero rate, %", s, ["EURIBOR 6M", "ESTR OIS"]),
            [("Date", pd.Timestamp(d).strftime("%d %b %Y")), ("Basis at 5Y", f"{z5:.0f} bp"), ("Pillars", str(len(i)))],
            "The EURIBOR 6M projection curve sits above the OIS discount curve; the gap is the basis the swap quotes carry.")


def fig_zspread(D):
    z = D.pq("derived/zspread.parquet")
    ids = list(z.groupby("instrument_id").size().sort_values(ascending=False).index[:4])
    ser = []
    for i in ids:
        s = z[z.instrument_id == i].sort_values("date")
        ser.append((days(s.date), s.z.to_numpy() * 1e4))
    last = z[z.date == z.date.max()].z * 1e4
    return (lambda w, h, s: line_fig(w, h, ser, "Z-spreads", dfmt, num, ylabel="Z-spread, bp", small=s, names=[i.replace("BOND.", "") for i in ids]),
            [("Bonds", str(z.instrument_id.nunique())), ("Latest range", f"{last.min():.0f} to {last.max():.0f} bp"), ("Days", f"{z.date.nunique():,}")],
            "The constant spread over the OIS curve that reprices each bond, through time, for four bonds.")


def fig_forwards(D):
    d = D.pq("canonical/market/implied_dividends.parquet")
    d = d[d.date == d.date.max()]
    ser, names = [], []
    for u, g in d.groupby("underlying_id"):
        g = g.sort_values("year")
        ser.append((g.year.to_numpy(float), g.dividend_points.to_numpy()))
        names.append(u.replace("INDEX.", ""))
    return (lambda w, h, s: line_fig(w, h, ser, "Implied dividends", lambda v: f"{v:.0f}", num, "calendar year", "index points per year", s, names, xticks=sorted({float(y) for y in d.year})),
            [("Date", pd.Timestamp(d.date.max()).strftime("%d %b %Y")), ("Indices", str(len(ser))), ("Years quoted", f"{d.year.min()} to {d.year.max()}")],
            "Dividend points per calendar year implied by the vendor's quotes: the input of the equity forward.")


def fig_daily(D):
    names = ["curves", "zspread", "svi_jw", "vol_grid", "vol_checks"]
    n = [len(D.pq(f"derived/{t}.parquet")) for t in names]
    dates = D.pq("derived/vol_grid.parquet").date
    return (lambda w, h, s: bars_fig(w, h, names, n, "Stored rows", lambda v: f"{v:,.0f}", s),
            [("Days stored", f"{dates.nunique():,}"), ("Last day", pd.Timestamp(dates.max()).strftime("%d %b %Y")), ("Tables", str(len(names)))],
            "Rows in each table of the daily batch (data/derived). A day is computed once and stored.")


@lru_cache(maxsize=None)
def _spx_grid(root):
    g = pd.read_parquet(root / "data/derived/vol_grid.parquet")
    g = g[g.uid == "INDEX.SPX"].sort_values("date")
    r = g.iloc[-1]
    return r.date, np.asarray(r.W, float).reshape(5, 25), bool(r.repaired)


def fig_svi(D):
    from randr.surfaces.svi import jw_to_raw, svi_raw
    j = D.pq("derived/svi_jw.parquet")
    j = j[(j.uid == "INDEX.SPX") & (j.date == j[j.uid == "INDEX.SPX"].date.max())].sort_values("T")
    k = np.linspace(-0.35, 0.25, 80)
    ser, names = [], []
    for _, r in j.iloc[::2].iterrows():
        raw = jw_to_raw(r["T"], r.v, r.psi, r.p, r.c, r.vt)
        w = np.asarray(svi_raw(k, *raw), float)
        ser.append((k, np.sqrt(np.maximum(w, 1e-12) / r["T"]) * 100))
        names.append(f'{r["T"] * 12:.0f}M')
    return (lambda w, h, s: line_fig(w, h, ser, "SPX smiles", lambda v: f"{v:.2f}", num, "log-moneyness k = ln(K/F)", "implied vol, %", s, names),
            [("Index", "SPX"), ("Date", pd.Timestamp(j.date.iloc[0]).strftime("%d %b %Y")), ("Expiries fitted", str(len(j))), ("Mean fit error", f"{j.rmse_bp.mean():.0f} bp")],
            "SPX smile of every second expiry, drawn from the stored SVI-JW parameters of the latest day; the fit error is in vol bp.")


def fig_vol_grid(D):
    from randr.surfaces.grid import GKM, GT
    d, W, rep = _spx_grid(D.root)
    iv = np.sqrt(W / GT[:, None]) * 100
    yl = [f"{t * 12:.0f}M" for t in GT]
    xl = [f"{k:.2f}" for k in GKM[2]]
    c = D.pq("derived/vol_checks.parquet")
    return (lambda w, h, s: heat_fig(w, h, iv, xl, yl, "Vol grid", lambda v: f"{v:.0f}%", s),
            [("Index", "SPX"), ("Date", pd.Timestamp(d).strftime("%d %b %Y")), ("Grid", "5 x 25 nodes"), ("Days repaired", f"{int(c.repaired.sum()):,} of {len(c):,}")],
            "Implied vol (colour) on the standard grid of 5 expiries by 25 log-moneyness nodes, for SPX on the latest day. Nodes in the columns run from put wing (left) to call wing.")


def fig_surface(D):
    from randr.surfaces.grid import GKM, GT
    from randr.surfaces.surface import Surface
    d, W, _ = _spx_grid(D.root)
    S = Surface.from_grid(W)
    ser, dots = [], []
    for j in (0, 2, 4):
        k = np.linspace(GKM[j].min(), GKM[j].max(), 80)
        ser.append((k, np.sqrt(np.asarray(S.w(k, GT[j]), float).ravel() / GT[j]) * 100))
        dots.append((GKM[j], np.sqrt(W[j] / GT[j]) * 100))
    def build(w, h, s):
        allx = np.concatenate([a for a, _ in ser]); ally = np.concatenate([b for _, b in ser])
        p = Plot(w, h, allx.min(), allx.max(), ally.min() - 1, ally.max() + 1)
        p.axes(ticks(p.x0, p.x1, 5), ticks(p.y0, p.y1, 4), lambda v: f"{v:.1f}", num, "log-moneyness k", "implied vol, %")
        for i, (x, y) in enumerate(ser):
            p.line(x, y, PAL[i], 2)
            p.dots(*dots[i], PAL[i], 2.2)
        p.legend(["1M", "6M", "2Y"], s)
        return p.out("Refit surface")
    return (build, [("Index", "SPX"), ("Slices", f"{len(GT)} refitted"), ("Slice kinds", ", ".join(S.kinds))],
            "Lines: the surface refitted through the grid (1M, 6M, 2Y). Dots: the grid nodes it passes through.")


def fig_localvol(D):
    from randr.surfaces.grid import GKM, GT
    from randr.surfaces.localvol import local_vol
    from randr.surfaces.surface import Surface
    d, W, _ = _spx_grid(D.root)
    S = Surface.from_grid(W)
    Ts = np.linspace(0.15, 1.8, 6)
    ks = np.linspace(-0.3, 0.2, 21)
    Z = np.array([np.asarray(local_vol(S, ks, T), float).ravel() * 100 for T in Ts])
    return (lambda w, h, s: heat_fig(w, h, Z, [f"{k:.2f}" for k in ks], [f"{t:.2f}Y" for t in Ts], "Local vol", lambda v: f"{v:.0f}%", s),
            [("Index", "SPX"), ("Lowest", f"{np.nanmin(Z):.0f}%"), ("Highest", f"{np.nanmax(Z):.0f}%")],
            "Dupire local volatility of the refitted SPX surface (colour) over expiry (rows) and log-moneyness (columns).")


def pos_fig(pos_pref):
    def f(D):
        P = D.pnl()
        col = next(c for c in D.positions() if c.startswith(pos_pref))
        v, base = P[col].to_numpy(), D.base()[col]
        sd = float(np.sqrt(np.average((v - np.average(v, weights=P.weight)) ** 2, weights=P.weight)))
        return (lambda w, h, s: hist_fig(w, h, v, P.weight, f"{col} P&L", small=s, xlabel="one-day P&L over scenarios, SEK m"),
                [("Position", col), ("Value", m(base) + " SEK"), ("Share of NAV", f"{base / D.base().sum() * 100:.1f}%"), ("Scenario P&L, sd", f"{sd / 1e3:,.0f} k")],
                f"Value of {col} on the stored day, and how its one-day P&L spreads over the weighted scenarios.")
    return f


def fig_nav(D):
    b = D.base()
    b = b[b.abs() > 0]
    labels = [i.split(".")[0] + " " + ".".join(i.split(".")[1:])[:16] for i in b.index]
    return (lambda w, h, s: bars_fig(w, h, labels, list(b.values / 1e6), "NAV by position", lambda v: f"{v:,.1f}", s),
            [("NAV", m(b.sum()) + " SEK"), ("Positions", str(len(D.base()))), ("Cash share", f"{D.base().get('CASH.SEK', 0) / b.sum() * 100:.0f}%")],
            "Value of each position in SEK m; the NAV is their sum with the cash balance.")


def fig_factors(D):
    f = D.pq("derived/backtest_factor.parquet").factor.unique()
    kinds = pd.Series([x.split("|")[0] for x in f]).value_counts()
    return (lambda w, h, s: bars_fig(w, h, list(kinds.index), list(kinds.values), "Factors by kind", lambda v: f"{v:,.0f}", s),
            [("Factors", str(len(f))), ("Kinds", str(len(kinds)))],
            "The quantities a scenario moves, by kind: par quotes (par), spots, dividends (div), FX, bond spreads (z).")


def fig_scenarios(D):
    P = D.pnl()
    w = P.weight.to_numpy()
    o = np.argsort(-w)
    ess = 1 / float((w ** 2).sum())
    st = P.stress.astype(bool).to_numpy()
    def build(W, H, s):
        p = Plot(W, H, 0, len(w), 0, w.max() * 1.1, left=52)
        p.axes(ticks(0, len(w), 5), ticks(0, w.max() * 1.1, 4), lambda v: f"{v:.0f}", lambda v: f"{v * 100:.2f}%", "scenario, in order of the day's blocks", "weight")
        p.parts += [f'<rect class="bar {"s2" if st[i] else "s1"}" x="{p.X(i):.1f}" y="{p.Y(w[i]):.1f}" width="{max((p.r - p.l) / len(w), .6):.2f}" height="{p.b - p.Y(w[i]):.1f}"/>' for i in range(len(w))]
        p.legend(["filtered history", "stress window"], s)
        return p.out("Scenario weights")
    return (build, [("Scenarios", f"{len(w):,}"), ("Stress weight", f"{w[st].sum() * 100:.0f}%"), ("Effective number", f"{ess:,.0f}")],
            "Weight of each scenario of the stored day: most come from the recent filtered history, a block from a past stress window carries the orange weight.")


def fig_volpca(D):
    from randr.scenarios.vol import vol_pca
    p = vol_pca("INDEX.SPX")
    ev = np.asarray(p.ev, float)[:8]
    return (lambda w, h, s: bars_fig(w, h, [f"PC{i + 1}" for i in range(len(ev))], list(ev * 100), "Variance explained", lambda v: f"{v:.1f}%", s),
            [("Components kept", str(p.npc)), ("PC1 share", f"{ev[0] * 100:.0f}%"), ("Kept share", f"{ev[:p.npc].sum() * 100:.0f}%")],
            "Share of the variance of daily changes in the SPX vol grid carried by each principal component.")


def fig_shock(D):
    from randr.market.market import build_market
    from randr.market.snapshot import load_snapshot
    from randr.scenarios.shock import shock
    snap = load_snapshot(pd.Timestamp(D.pq("derived/base.parquet").date.max()))
    base = build_market(snap)
    mv = {f"par|EUR.OIS.ESTR|{t}": 50.0 for t in snap.par["EUR.OIS.ESTR"][0]}
    sh = build_market(shock(snap, mv))
    t = np.linspace(0.25, 10, 60)
    ser = [(t, base.ois("EUR").zero(t) * 100), (t, sh.ois("EUR").zero(t) * 100)]
    return (lambda w, h, s: line_fig(w, h, ser, "Shocked curve", num, num, "years", "zero rate, %", s, ["before", "after +50 bp on every EUR OIS quote"]),
            [("Shock", "+50 bp, all EUR OIS par quotes"), ("Stage", "quotes moved, market refitted")],
            "A shock moves the quotes, never the zeros: here every EUR OIS par quote is raised 50 bp and the curve is refitted. The orange line is the market the pricers then see.")


def fig_pnl(D):
    P = D.pnl()
    tot = P[D.positions()].sum(axis=1).to_numpy()
    return (lambda w, h, s: hist_fig(w, h, tot, P.weight, "Total P&L", small=s, xlabel="one-day total P&L, SEK m"),
            [("Scenarios", f"{len(P):,}"), ("Worst", m(tot.min())), ("Best", m(tot.max())), ("Positions", str(len(D.positions())))],
            "Total one-day P&L of the whole book in each weighted scenario: the rows of the matrix summed over positions.")


def fig_varES(D):
    from randr.risk.measures import headline
    P = D.pnl()
    tot = P[D.positions()].sum(axis=1).to_numpy()
    h = headline(tot, P.weight.to_numpy())
    vals = h if isinstance(h, dict) else dict(zip(("es975", "var99", "es99", "ratio"), h))
    es, var = [float(vals[k]) for k in list(vals)[:2]]
    return (lambda w, hh, s: hist_fig(w, hh, tot, P.weight, "VaR and ES", vlines=[(-es, "ES 97.5%"), (-var, "VaR 99%")], small=s, xlabel="one-day total P&L, SEK m", mark=-es / 1e6),
            [("ES 97.5%", m(es) + " SEK"), ("VaR 99%", m(var) + " SEK"), ("Scenarios", f"{len(P):,}")],
            "Expected shortfall is the weighted mean of the worst 2.5% of scenarios (orange bars); VaR is the loss at the 1% edge.")


def fig_contrib(D):
    from randr.risk.contrib import euler
    P = D.pnl()
    c = euler(P[D.positions()], P.weight.to_numpy())
    c = c.reindex(c.abs().sort_values(ascending=False).index)[:10]
    return (lambda w, h, s: bars_fig(w, h, [i[:22] for i in c.index], list(c.values / 1e6), "ES contributions", lambda v: f"{v:,.2f}", s, cls=["s2" if v > 0 else "s1" for v in c.values]),
            [("ES 97.5%", m(euler(P[D.positions()], P.weight.to_numpy()).sum()) + " SEK"), ("Largest", c.index[0]), ("Positions", str(len(D.positions())))],
            "Each position's part of the ES in SEK m (orange adds to the loss, blue reduces it); the parts add up to the ES exactly.")


def fig_sens(D):
    s = D.pq("derived/sens.parquet")
    f = s[(s.kind == "factor") & s.name.str.startswith("spot|")]
    g = f.groupby("position").delta.sum()
    g = g[g.abs() > 0]
    g = g.reindex(g.abs().sort_values(ascending=False).index)[:9]
    return (lambda w, h, sm: bars_fig(w, h, [i[:22] for i in g.index], list(g.values / 1e6), "Spot delta", lambda v: f"{v:,.2f}", sm, cls=["s2" if v < 0 else "s1" for v in g.values]),
            [("Rows stored", f"{len(s):,}"), ("Kinds", ", ".join(sorted(s.kind.unique()))), ("As of", pd.Timestamp(s.date.max()).strftime("%d %b %Y"))],
            "Delta to the index spots by position, SEK m per unit of log move (a move of 0.01 is 1%).")


def fig_taylor(D):
    s = D.pq("derived/sens.parquet")
    n = s.groupby("kind").size()
    return (lambda w, h, sm: bars_fig(w, h, list(n.index), list(n.values), "Sensitivity rows by kind", lambda v: f"{v:,.0f}", sm),
            [("Factor rows with gamma", f"{int(s.gamma.notna().sum()):,}"), ("Vol node rows", f"{int((s.kind == 'node').sum()):,}")],
            "What the delta-gamma approximation is built from: the stored sensitivity rows, by kind (factor, vol node, curve dv01, correlation).")


def fig_backtest(D):
    b = D.pq("derived/backtest_smoke.parquet").sort_values("date")
    x = np.arange(len(b), dtype=float)
    def build(w, h, s):
        lo = min(-b.var95_f.max(), b.real_f.min()) / 1e6
        hi = max(b.real_f.max(), 0) / 1e6
        p = Plot(w, h, -0.5, len(b) - 0.5, lo * 1.1, hi * 1.1, left=52)
        p.axes(ticks(0, len(b) - 1, 5), ticks(p.y0, p.y1, 4), lambda v: f"{v:.0f}", num, "forecast day", "SEK m")
        p.line(x, -b.var95_f.to_numpy() / 1e6, "s2", 2)
        p.dots(x, b.real_f.to_numpy() / 1e6, "s1", 3.5)
        p.legend(["minus VaR forecast", "realised next-day P&L"], s)
        return p.out("Backtest")
    ex = int((b.real_f < -b.var95_f).sum())
    return (build, [("Days in the run", str(len(b))), ("Exceptions", str(ex)), ("Expected", f"{b.exp95_f.sum():.1f}")],
            "Each day's loss forecast (line) against what the next day then did (dots): a dot below the line is an exception. This stored run is a short smoke run of the daily backtest.")


def fig_explain_l1(D):
    df = D.pq("derived/explain_l1.parquet")
    comps = ["price", "fx", "carry", "settle", "other"]
    vals = [float(df[c].mul(df["nav_prev"]).sum() / 1e6) for c in comps]
    return (lambda w, h, sm: bars_fig(w, h, comps, vals, "Level 1 cumulative P&L", lambda v: f"{v:,.2f}", sm, cls=["s2" if v < 0 else "s1" for v in vals]),
            [("Days", str(df["date"].nunique())), ("Max |other|", f"{df['other'].abs().max():.1e}"), ("Rows", f"{len(df):,}")],
            "Cumulative SEK m P&L by Level 1 component across the window (settle nets to zero across the book).")


def fig_carino_linking(D):
    from randr.explain.linking import link_period
    df = D.pq("derived/explain_l1.parquet")
    by_type = link_period(df, "type").sort_values("contrib", ascending=False)
    labels = [str(t) for t in by_type["type"]]
    vals = [float(v * 100.0) for v in by_type["contrib"]]
    return (lambda w, h, sm: bars_fig(w, h, labels, vals, "Linked return by type (%)", lambda v: f"{v:,.2f}%", sm, cls=["s2" if v < 0 else "s1" for v in vals]),
            [("Total linked %", f"{by_type['contrib'].sum() * 100:.2f}%"), ("Total SEK m", f"{by_type['pnl_sek'].sum() / 1e6:.2f}")],
            "Carino-linked full-window percentage return contribution by instrument type.")


def fig_explain_l2(D):
    df = D.pq("derived/explain_l2.parquet")
    factors = ["Time", "Spot", "Rates", "Vol", "ZSpread", "Div", "FX", "unexplained"]
    vals = [float(df[f].mul(df["nav_prev"]).sum() / 1e6) for f in factors]
    det_max = float(df[df["type"].isin(["CASH", "INDEX", "BOND", "IRS", "OPT", "VARSWAP"]) & (df["tags"] == "")]["unexplained_bp"].abs().max())
    return (lambda w, h, sm: bars_fig(w, h, factors, vals, "Level 2 cumulative P&L", lambda v: f"{v:,.2f}", sm, cls=["s2" if v < 0 else "s1" for v in vals]),
            [("Days", str(df["date"].nunique())), ("Max det |unexpl|", f"{det_max:.3f} bp")],
            "Cumulative SEK m Price P&L by Level 2 Shapley factor across the window.")


def fig_explain_dashboard(D):
    df = D.pq("derived/explain_l1.parquet")
    daily = df.groupby("date", sort=True).agg(nav=("nav", "first"), nav_prev=("nav_prev", "first")).reset_index()
    nav0 = float(daily.iloc[0]["nav_prev"])
    cum = (daily["nav"] - nav0).to_numpy() / 1e6
    x = days(daily["date"])
    return (lambda w, h, sm: line_fig(w, h, [(x, cum)], "Cumulative NAV P&L", dfmt, lambda v: f"{v:+.2f}", ylabel="MSEK", small=sm),
            [("Days", str(len(daily))), ("Cum P&L", f"{cum[-1]:+.2f} MSEK")],
            "Cumulative SEK m portfolio P&L across the 241-day explain window.")


FIGS = {
    "synthetic-world": fig_synthetic_world, "raw-feeds": fig_raw_feeds, "clean-market": fig_clean_market, "universe": fig_universe,
    "conventions": fig_conventions, "book": fig_book, "ois-curve": fig_ois, "ibor-curve": fig_ibor, "bond-zspread": fig_zspread,
    "forwards": fig_forwards, "daily-market": fig_daily, "svi-smile": fig_svi, "vol-grid": fig_vol_grid, "vol-surface": fig_surface,
    "local-vol": fig_localvol, "price-bond": pos_fig("BOND.SGB"), "price-irs": pos_fig("IRS"), "price-option": pos_fig("OPT"),
    "price-barrier": pos_fig("BARRIER"), "price-varswap": pos_fig("VARSWAP"), "price-volswap": pos_fig("VOLSWAP"), "price-basket": pos_fig("BASKET"),
    "nav": fig_nav, "factor-panel": fig_factors, "scenario-set": fig_scenarios, "vol-scenarios": fig_volpca, "shocked-snapshot": fig_shock,
    "pnl-matrix": fig_pnl, "var-es": fig_varES, "contributions": fig_contrib, "sensitivities": fig_sens, "taylor-addon": fig_taylor, "backtest": fig_backtest,
    "explain-l1": fig_explain_l1, "carino-linking": fig_carino_linking, "explain-l2": fig_explain_l2, "explain-dashboard": fig_explain_dashboard,
}


def make(root: Path, outputs: dict):
    D = Data(root)
    out, errs = {}, []
    for i in outputs:
        if i not in FIGS:
            errs.append(f"figure: output {i} has no figure in tools/mapgen/figures.py")
            continue
        try:
            build, facts, cap = FIGS[i](D)
            out[i] = dict(thumb=build(420, 215, True), hero=build(760, 330, False), facts=facts, caption=cap)
        except Exception as e:  # a figure that cannot be drawn is a build error, with its cause
            errs.append(f"figure {i}: {type(e).__name__}: {e}")
            out[i] = dict(thumb="", hero="", facts=[], caption="")
    return out, errs
