"""Build reports/curves_and_surfaces.html: how curves, forwards and vol surfaces are fitted, used and shocked.

    uv run python scripts/build_curves_surfaces.py               # reuses data/_cache/curves_figures.pkl when only text changed
    uv run python scripts/build_curves_surfaces.py --recompute   # force the full computation (about 8 minutes)

Figures are computed here from data/canonical (illustrative fits with the generator's simplified conventions),
not by the production fitting code. Formulas are TeX, rendered by KaTeX. Styles: writeup.css + curves.css.
"""
from __future__ import annotations

import hashlib
import html
import json
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as pads
from scipy import sparse
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import brentq, least_squares, linprog
from scipy.stats import norm

import build_writeup as bw
from randr.marketdata.simulate import ns_zero
from randr.marketdata.smiles import SmileShapes

CANON, TRUTH = Path("data/canonical"), Path("data/_generator_truth")
MK = CANON / "market"
OUT = Path("reports/curves_and_surfaces.html")
MINUS = bw.MINUS
T = bw.T


# ------------------------------------------------------------------ chart: lines with per-series options
def svg_lines(series, *, w=400, h=210, unit="", xkind="num", xticks=None, zero=False, label="", logx=False, ylim=None):
    """series: dict(name, x, y, slot, dash?, dots?, line?=True, lab?=True)."""
    L, R, Tp, B = 44, 104, 10, 22
    for s in series:
        x = bw._days(s["x"]) if xkind == "date" else np.asarray(s["x"], float)
        s["_x"] = np.log(x) if logx else x
    allx = np.concatenate([s["_x"] for s in series])
    ally = np.concatenate([np.asarray(s["y"], float) for s in series])
    ally = ally[np.isfinite(ally)]
    x0, x1 = allx.min(), allx.max()
    lo, hi = (ally.min(), ally.max()) if ylim is None else ylim
    if zero:
        lo, hi = min(lo, 0), max(hi, 0)
    ticks = bw._nice(lo, hi)
    lo, hi = min(lo, ticks[0]), max(hi, ticks[-1])
    px = lambda v: L + (v - x0) / (x1 - x0 or 1) * (w - L - R)
    py = lambda v: Tp + (hi - v) / (hi - lo or 1) * (h - Tp - B)
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{html.escape(label)}">']
    for t in ticks:
        out.append(f'<line class="grid" x1="{L}" x2="{w - R}" y1="{py(t):.1f}" y2="{py(t):.1f}"/>'
                   f'<text class="tick" x="{L - 6}" y="{py(t) + 3.5:.1f}" text-anchor="end">{bw._fmt(t, unit)}</text>')
    if zero and lo < 0 < hi:
        out.append(f'<line class="zero" x1="{L}" x2="{w - R}" y1="{py(0):.1f}" y2="{py(0):.1f}"/>')
    if xkind == "date":
        d0, d1 = pd.Timestamp(int(x0), unit="D"), pd.Timestamp(int(x1), unit="D")
        marks = ([(pd.Timestamp(f"{y}-01-01"), str(y)) for y in range(d0.year + 1, d1.year + 1)] if (d1 - d0).days > 500
                 else [(m, f"{m:%b %y}") for m in pd.date_range(d0, d1, freq="QS")])
        for m, lab in marks:
            out.append(f'<text class="tick" x="{px(bw._days([m])[0]):.1f}" y="{h - 6}" text-anchor="middle">{lab}</text>')
    else:
        for xv, lab in (xticks or []):
            out.append(f'<text class="tick" x="{px(np.log(xv) if logx else xv):.1f}" y="{h - 6}" text-anchor="middle">{lab}</text>')
    ends = []
    for s in series:
        x, y = s["_x"], np.asarray(s["y"], float)
        ok = np.isfinite(y) & (y >= lo - 1e-12) & (y <= hi + 1e-12)
        x, y = x[ok], y[ok]
        if len(x) > 700:
            idx = np.unique(np.linspace(0, len(x) - 1, 700).astype(int))
            x, y = x[idx], y[idx]
        if s.get("line", True):
            pts = " ".join(f"{px(a):.1f},{py(b):.1f}" for a, b in zip(x, y))
            dash = ' stroke-dasharray="4 3"' if s.get("dash") else ""
            thin = " thin" if s.get("thin") else ""
            out.append(f'<polyline class="ln s{s["slot"]}{thin}"{dash} points="{pts}"/>')
        if s.get("dots"):
            out += [f'<circle class="dot s{s["slot"]}" cx="{px(a):.1f}" cy="{py(b):.1f}" r="2.8"/>' for a, b in zip(x, y)]
        if s.get("lab", True) and len(y):
            ends.append([py(y[-1]), s["name"], s["slot"]])
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 13)
    for yy, name, sl in ends:
        out.append(f'<text class="lab s{sl}" x="{w - R + 8}" y="{yy + 4:.1f}">{html.escape(name)}</text>')
    out.append("</svg>")
    return "".join(out)


def svg_hist(vals, wts, marks, *, w=400, h=210, bins=36, unit="", label=""):
    """Weighted histogram (bar height: share of total weight, %). marks: (x, name, slot) drawn as vertical lines with a label."""
    L, R, Tp, B = 44, 12, 22, 22
    vals, wts = np.asarray(vals, float), np.asarray(wts, float)
    cnt, edges = np.histogram(vals, bins=bins, weights=wts / wts.sum() * 100)
    ticks = bw._nice(0, cnt.max())
    hi = max(ticks[-1], cnt.max())
    x0, x1 = edges[0], edges[-1]
    px = lambda v: L + (v - x0) / (x1 - x0) * (w - L - R)
    py = lambda v: Tp + (hi - v) / hi * (h - Tp - B)
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{html.escape(label)}">']
    for t in ticks:
        out.append(f'<line class="grid" x1="{L}" x2="{w - R}" y1="{py(t):.1f}" y2="{py(t):.1f}"/><text class="tick" x="{L - 6}" y="{py(t) + 3.5:.1f}" text-anchor="end">{bw._fmt(t, "%")}</text>')
    for c, a, b in zip(cnt, edges[:-1], edges[1:]):
        out.append(f'<rect class="bar s0" x="{px(a) + 0.5:.1f}" y="{py(c):.1f}" width="{max(px(b) - px(a) - 1, 0.5):.1f}" height="{py(0) - py(c):.1f}"/>')
    for t in bw._nice(x0, x1):
        if x0 <= t <= x1:
            out.append(f'<text class="tick" x="{px(t):.1f}" y="{h - 6}" text-anchor="middle">{bw._fmt(t, unit)}</text>')
    for xv, name, sl, anchor in marks:
        out.append(f'<line class="mk s{sl}" x1="{px(xv):.1f}" x2="{px(xv):.1f}" y1="{Tp - 4}" y2="{py(0):.1f}"/>'
                   f'<text class="lab s{sl}" x="{px(xv) + (4 if anchor == "start" else -4):.1f}" y="{Tp - 8}" text-anchor="{anchor}">{html.escape(name)}</text>')
    out.append("</svg>")
    return "".join(out)


TENOR_TICKS = [(0.25, "3M"), (1, "1Y"), (2, "2Y"), (5, "5Y"), (10, "10Y"), (30, "30Y")]


# ------------------------------------------------------------------ data
CQ = pd.read_parquet(MK / "curve_quotes.parquet")
CQ["date"] = pd.to_datetime(CQ.date)
T0 = CQ.date.max()
PARAMS = json.loads((TRUTH / "params.json").read_text())


def quotes(curve, date=T0):
    q = CQ[(CQ.curve_id == curve) & (CQ.date == date)].sort_values("tenor_years")
    return q.tenor_years.values, q.value.values


def panel(curve):
    """date x tenor_years, values in decimal."""
    return CQ[CQ.curve_id == curve].pivot_table(index="date", columns="tenor_years", values="value").sort_index()


# ------------------------------------------------------------------ curves (generator conventions: annual fixed leg, simple < 1Y)
class Curve:
    def __init__(self, t, z, method):
        self.t, self.z, self.m = np.asarray(t, float), np.asarray(z, float), method
        if method == "spline":
            self.cs = CubicSpline(self.t, self.z, bc_type="natural")

    def zero(self, x):
        x = np.atleast_1d(np.asarray(x, float))
        if self.m == "flat":   # log-linear discount factors = piecewise flat forwards
            y = np.interp(x, np.r_[0.0, self.t], np.r_[0.0, self.z * self.t])
            return y / np.maximum(x, 1e-12)
        return np.where(x < self.t[0], self.z[0], np.where(x > self.t[-1], self.z[-1], self.cs(np.clip(x, self.t[0], self.t[-1]))))

    def df(self, x):
        x = np.atleast_1d(np.asarray(x, float))
        return np.exp(-self.zero(x) * x)

    def fwd(self, x, h=1e-4):
        x = np.asarray(x, float)
        return -(np.log(self.df(x + h)) - np.log(self.df(x - h))) / (2 * h)

    def simple_fwd(self, x, tau):
        x = np.asarray(x, float)
        return (self.df(x) / self.df(x + tau) - 1) / tau


def pay_times(t):
    pay = np.arange(1, int(round(t)) + 1, dtype=float)
    f = t % 1
    return np.r_[f, pay[:-1] + f] if f else pay


def par_ois(c, t):
    if t < 1:
        return (1 / c.df(t)[0] - 1) / t
    p = pay_times(t)
    return (1 - c.df(p)[-1]) / (c.df(p) * np.diff(np.r_[0.0, p])).sum()


def par_ibor(proj, disc, t, tau):
    p = pay_times(t)
    fl = np.arange(tau, t + 1e-9, tau)
    L = (proj.df(fl - tau) / proj.df(fl) - 1) / tau
    return (tau * L * disc.df(fl)).sum() / (disc.df(p) * np.diff(np.r_[0.0, p])).sum()


def bootstrap(t, q, method):
    sol = least_squares(lambda z: np.array([par_ois(Curve(t, z, method), x) for x in t]) - q, q.copy(), xtol=1e-15, ftol=1e-15, gtol=1e-15)
    return Curve(t, sol.x, method), float(np.abs(sol.fun).max())


def bootstrap_proj(t, q, disc, tau, method="spline"):
    sol = least_squares(lambda z: np.array([par_ibor(Curve(t, z, method), disc, x, tau) for x in t]) - q, q.copy(), xtol=1e-15, ftol=1e-15, gtol=1e-15)
    return Curve(t, sol.x, method), float(np.abs(sol.fun).max())


def truth_curve(ccy, date=T0):
    r = pd.read_parquet(TRUTH / "rates.parquet")
    r = r[(r.ccy == ccy) & (pd.to_datetime(r.date) == date)].iloc[0]
    lam = PARAMS["rates"]["ccy"][ccy]["ns_lambda"]
    return lambda x: ns_zero(np.asarray(x, float)[None, :], np.array([[r.b0]]), np.array([[r.b1]]), np.array([[r.b2]]), lam)[0]


LAM, RW = 0.94, 250                                 # EWMA decay; rate and equity scenario window in days


def ewma_sigma(dx, lam=LAM, warm=60):
    """Forecast sigma for each day (uses changes up to the day before) and the forecast for tomorrow."""
    dx = np.asarray(dx, float)
    s2 = np.empty(len(dx) + 1)
    s2[0] = np.nanmean(dx[:warm] ** 2)
    for i, d in enumerate(dx):
        s2[i + 1] = lam * s2[i] + (1 - lam) * (d * d if np.isfinite(d) else s2[i])
    return np.sqrt(s2[:-1]), np.sqrt(s2[-1])


def pca(X):
    X = X - X.mean(0)
    val, vec = np.linalg.eigh(np.cov(X, rowvar=False))
    o = np.argsort(val)[::-1]
    return val[o] / val.sum(), vec[:, o]


# ------------------------------------------------------------------ equity forward and dividends
IDX = pd.read_parquet(MK / "index_eod.parquet")
IDX["date"] = pd.to_datetime(IDX.date)
DIV = pd.read_parquet(MK / "implied_dividends.parquet")
DIV["date"] = pd.to_datetime(DIV.date)


def div_profile(uid):
    """Share of a calendar year's dividends paid in each month, from the history of daily ex-dividend points."""
    d = IDX[IDX.instrument_id == uid]
    m = d.groupby(d.date.dt.month).dividend_points.sum()
    m = m.reindex(range(1, 13), fill_value=0.0)
    return (m / m.sum()).values


def pv_divs(uid, ois, horizon, date=T0):
    """PV of dividends paid in (date, date + horizon], from implied points per calendar year spread by the monthly profile."""
    pts = DIV[(DIV.underlying_id == uid) & (DIV.date == date)].set_index("year").dividend_points
    prof = div_profile(uid)
    out = []
    for H in np.atleast_1d(horizon):
        end = date + pd.Timedelta(days=365.25 * H)
        pv = 0.0
        for y, p in pts.items():
            for mth in range(1, 13):
                mid = pd.Timestamp(year=int(y), month=mth, day=15)
                if date < mid <= end:
                    t = (mid - date).days / 365.25
                    pv += p * prof[mth - 1] * ois.df(t)[0]
        out.append(pv)
    return np.array(out)


def third_friday(y, m):
    d = pd.Timestamp(year=y, month=m, day=1)
    return d + pd.Timedelta(days=(4 - d.weekday()) % 7 + 14)


# ------------------------------------------------------------------ eSSVI
def essvi_w(k, theta, rho, eta, gamma):
    phi = eta / (theta ** gamma * (1 + theta) ** (1 - gamma))
    return 0.5 * theta * (1 + rho * phi * k + np.sqrt((phi * k + rho) ** 2 + 1 - rho ** 2))


def fit_essvi(grid):
    """grid: columns T, k, iv. Per-slice theta_j and rho_j, shared eta and gamma (power-law phi)."""
    Ts = np.sort(grid["T"].unique())
    j = np.searchsorted(Ts, grid["T"].values)
    k, iv, Tv = grid.k.values, grid.iv.values, grid["T"].values
    wt = np.where(Tv < 0.05, 0.3, 1.0)
    atm = grid.assign(a=np.abs(grid.k)).sort_values("a").groupby("T").iv.first().reindex(Ts).values
    n = len(Ts)
    x0 = np.r_[atm ** 2 * Ts, np.full(n, -0.6), 1.0, 0.4]
    lo = np.r_[np.full(n, 1e-6), np.full(n, -0.999), 1e-3, 0.01]
    hi = np.r_[np.full(n, 5.0), np.full(n, 0.999), 10.0, 0.99]

    def res(x):
        th, rh, eta, gam = x[:n], x[n:2 * n], x[2 * n], x[2 * n + 1]
        w = essvi_w(k, th[j], rh[j], eta, gam)
        return wt * (np.sqrt(np.maximum(w, 1e-12) / Tv) - iv)

    sol = least_squares(res, x0, bounds=(lo, hi), xtol=1e-12, ftol=1e-12)
    x = sol.x
    p = dict(T=Ts, theta=x[:n], rho=x[n:2 * n], eta=x[2 * n], gamma=x[2 * n + 1])
    p["rmse_bp"] = float(np.sqrt(np.mean((res(x) / wt) ** 2)) * 1e4)
    phi = p["eta"] / (p["theta"] ** p["gamma"] * (1 + p["theta"]) ** (1 - p["gamma"]))
    p["but1"] = float((p["theta"] * phi * (1 + np.abs(p["rho"]))).max())
    p["but2"] = float((p["theta"] * phi ** 2 * (1 + np.abs(p["rho"]))).max())
    kk = np.linspace(-1.5, 1.0, 251)
    W = np.array([essvi_w(kk, th, rh, p["eta"], p["gamma"]) for th, rh in zip(p["theta"], p["rho"])])
    p["calendar_ok"] = bool((np.diff(W, axis=0) >= -1e-12).all())
    p["g_min"] = float(min(g_func(kk, th, rh, p["eta"], p["gamma"]).min() for th, rh in zip(p["theta"], p["rho"])))
    return p


def g_func(k, th, rh, eta, gam, h=1e-4):
    w = essvi_w(k, th, rh, eta, gam)
    w1 = (essvi_w(k + h, th, rh, eta, gam) - essvi_w(k - h, th, rh, eta, gam)) / (2 * h)
    w2 = (essvi_w(k + h, th, rh, eta, gam) - 2 * w + essvi_w(k - h, th, rh, eta, gam)) / h ** 2
    return (1 - k * w1 / (2 * w)) ** 2 - w1 ** 2 / 4 * (1 / w + 0.25) + w2 / 2


def density(k, th, rh, eta, gam):
    w = essvi_w(k, th, rh, eta, gam)
    dm = -k / np.sqrt(w) - np.sqrt(w) / 2
    return g_func(k, th, rh, eta, gam) / np.sqrt(2 * np.pi * w) * np.exp(-dm ** 2 / 2)


# ------------------------------------------------------------------ SVI-JW
def svi_raw(k, a, b, rho, m, sig):
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sig ** 2))


def jw_to_raw(t, v, psi, p, c, vt):
    """Gatheral and Jacquier (2014), Lemma 3.2: SVI-JW (v, psi, p, c, v~) at expiry t to raw (a, b, rho, m, sigma)."""
    w = v * t
    sw = np.sqrt(w)
    b = sw * (c + p) / 2
    rho = 1 - p * sw / b
    beta = rho - 2 * psi * sw / b
    alpha = np.sign(beta) * np.sqrt(1 / beta ** 2 - 1)
    m = (v - vt) * t / (b * (-rho + np.sign(alpha) * np.sqrt(1 + alpha ** 2) - alpha * np.sqrt(1 - rho ** 2)))
    sig = alpha * m
    a = vt * t - b * sig * np.sqrt(1 - rho ** 2)
    return a, b, rho, m, sig


def raw_to_jw(t, a, b, rho, m, sig):
    w = a + b * (-rho * m + np.sqrt(m ** 2 + sig ** 2))
    sw = np.sqrt(w)
    return (w / t, b / (2 * sw) * (-m / np.sqrt(m ** 2 + sig ** 2) + rho), b * (1 - rho) / sw, b * (1 + rho) / sw,
            (a + b * sig * np.sqrt(1 - rho ** 2)) / t)


def svi_g(k, a, b, rho, m, sig):
    """Durrleman's g(k); g >= 0 everywhere means no butterfly arbitrage in the slice."""
    x = k - m
    r = np.sqrt(x ** 2 + sig ** 2)
    w, w1, w2 = a + b * (rho * x + r), b * (rho + x / r), b * sig ** 2 / r ** 3
    return (1 - k * w1 / (2 * w)) ** 2 - w1 ** 2 / 4 * (1 / w + 0.25) + w2 / 2


KCAL = np.linspace(-1.5, 1.0, 251)


def fit_svi_jw(grid, x0=None):
    """grid: columns T, k, iv. One free SVI-JW slice per expiry, least squares in vol, nothing tying slices together.
    Coordinates (v, u, p, c, r): psi = -p/2 + u (c + p)/2 and v~ = r v. The bounds only keep the map back to raw SVI defined."""
    Ts = np.sort(grid["T"].unique())
    out = dict(T=Ts, raw=[], jw=[], x=[], rmse_slice=[], kq=[])
    sq = []
    for j, t in enumerate(Ts):
        gg = grid[np.isclose(grid["T"], t)]
        k, iv = gg.k.values, gg.iv.values
        to_raw = lambda x: jw_to_raw(t, x[0], -x[2] / 2 + x[1] * (x[2] + x[3]) / 2, x[2], x[3], x[4] * x[0])
        res = lambda x: np.sqrt(np.maximum(svi_raw(k, *to_raw(x)), 1e-12) / t) - iv
        atm = iv[np.argmin(np.abs(k))]
        starts = [x0[j]] if x0 is not None else []
        starts += [np.array([atm ** 2, 0.3, 1.0, 0.3, 0.8]), np.array([atm ** 2, 0.15, 2.0, 0.5, 0.6])]
        best = None
        for s0 in starts:
            sol = least_squares(res, np.clip(s0, [1e-4, 1e-3, 1e-4, 1e-4, 1e-3], [9.0, 0.999, 50.0, 50.0, 0.999]),
                                bounds=([1e-5, 1e-4, 1e-5, 1e-5, 1e-4], [10.0, 0.9999, 100.0, 100.0, 0.9999]), xtol=1e-12, ftol=1e-12)
            if best is None or sol.cost < best.cost:
                best = sol
            if x0 is not None and np.sqrt(2 * best.cost / len(k)) < 3e-3:
                break
        x = best.x
        raw = to_raw(x)
        out["x"].append(x); out["raw"].append(raw); out["jw"].append(raw_to_jw(t, *raw)); out["kq"].append((float(k.min()), float(k.max())))
        r = res(x)
        sq.append(r ** 2); out["rmse_slice"].append(float(np.sqrt(np.mean(r ** 2)) * 1e4))
    out["rmse_bp"] = float(np.sqrt(np.mean(np.concatenate(sq))) * 1e4)
    # checks on the raw slices, inside the quoted strikes: density, and slices crossing (calendar) where both are quoted
    out["g_min"] = float(min(svi_g(np.linspace(*q, 101), *r).min() for r, q in zip(out["raw"], out["kq"])))
    gaps = []
    for j in range(len(Ts) - 1):
        kk = np.linspace(max(out["kq"][j][0], out["kq"][j + 1][0]), min(out["kq"][j][1], out["kq"][j + 1][1]), 101)
        gaps.append(float((svi_raw(kk, *out["raw"][j + 1]) - svi_raw(kk, *out["raw"][j])).min()))
    out["cal_gap"] = min(gaps)
    out["n_cross"] = int(sum(gp < -1e-8 for gp in gaps))
    out["calendar_ok"] = out["n_cross"] == 0
    out["wing_max"] = float(max(r[1] * (1 + abs(r[2])) for r in out["raw"]))       # raw SVI asymptotic slope; extrapolation caps it at 2
    return out


def _w_in(fit, j, k):
    """Slice j inside its quoted strikes: the fitted SVI."""
    return svi_raw(k, *fit["raw"][j])


def svi_slice(fit, j, k):
    """Slice j read with controlled extrapolation in k: SVI inside the quoted strikes; outside, straight on in total
    variance from the last quoted strike with that strike's slope, capped to [-2, 0] on the put side and [0, 2] on the call side (Lee)."""
    k0, k1 = fit["kq"][j]
    k = np.asarray(k, float)
    h = 1e-5
    sl = lambda kx: (_w_in(fit, j, kx + h) - _w_in(fit, j, kx - h)) / (2 * h)
    w = _w_in(fit, j, np.clip(k, k0, k1))
    w = np.where(k < k0, w + np.clip(sl(k0), -2, 0) * (k - k0), w)
    w = np.where(k > k1, w + np.clip(sl(k1), 0, 2) * (k - k1), w)
    return w


def svi_w(fit, k, T):
    """Total variance at any (k, T). In k: svi_slice. In T, at fixed k: each slice is first lifted to the running maximum of the
    slices before it (no calendar arbitrage between slices), then linear in total variance between slices, proportional to T
    before the first slice, and the last forward variance (floored at 0) carried on after the last."""
    Ts = fit["T"]
    k, T = np.broadcast_arrays(np.asarray(k, float), np.asarray(T, float))
    Wk = np.maximum.accumulate(np.array([svi_slice(fit, j, k) for j in range(len(Ts))]), axis=0)
    out = np.empty(k.shape)
    lo = T <= Ts[0]
    hi = T >= Ts[-1]
    mid = ~lo & ~hi
    out[lo] = (Wk[0] * T / Ts[0])[lo]
    slope = (Wk[-1] - Wk[-2]) / (Ts[-1] - Ts[-2])
    out[hi] = (Wk[-1] + np.maximum(slope, 0) * (T - Ts[-1]))[hi]
    j = np.clip(np.searchsorted(Ts, T) - 1, 0, len(Ts) - 2)
    a = (T - Ts[j]) / (Ts[j + 1] - Ts[j])
    ii = np.indices(k.shape)
    w_int = (1 - a) * Wk[(j,) + tuple(ii)] + a * Wk[(j + 1,) + tuple(ii)]
    out[mid] = w_int[mid]
    return out


def slice_g(fit, j, k, h=1e-4):
    """Durrleman's g(k) of the slice as read, by finite differences."""
    w, wp, wm = svi_slice(fit, j, k), svi_slice(fit, j, k + h), svi_slice(fit, j, k - h)
    w1, w2 = (wp - wm) / (2 * h), (wp - 2 * w + wm) / h ** 2
    return (1 - k * w1 / (2 * w)) ** 2 - w1 ** 2 / 4 * (1 / w + 0.25) + w2 / 2


def density_slice(fit, j, k):
    w = svi_slice(fit, j, k)
    dm = -k / np.sqrt(w) - np.sqrt(w) / 2
    return slice_g(fit, j, k) / np.sqrt(2 * np.pi * w) * np.exp(-dm ** 2 / 2)


def w_from_call(k, c):
    """Total variance from an undiscounted call on a forward of 1 (bisection, vectorised)."""
    lo, hi = np.full(np.shape(k), 1e-10), np.full(np.shape(k), 25.0)
    for _ in range(80):
        m = 0.5 * (lo + hi)
        up = call_n(k, m) < c
        lo, hi = np.where(up, m, lo), np.where(up, hi, m)
    return 0.5 * (lo + hi)


def quote_arb(grid):
    """Arbitrage in the quotes themselves: (calendar, butterfly). Calendar: a quote's total variance above the next expiry's, read linearly
    between that expiry's quotes at the same k. Butterfly: quoted call prices (forward units) not convex in strike."""
    from scipy.stats import norm
    Ts = np.sort(grid["T"].unique())
    sl = [grid[np.isclose(grid["T"], t)].sort_values("k") for t in Ts]
    cal = conv = False
    for j, (t, a) in enumerate(zip(Ts, sl)):
        k, w = a.k.values, a.iv.values ** 2 * t
        if j + 1 < len(Ts):
            b = sl[j + 1]
            inr = (k >= b.k.min()) & (k <= b.k.max())
            cal |= bool((inr & (np.interp(k, b.k.values, b.iv.values ** 2 * Ts[j + 1]) < w)).any())
        d1 = -k / np.sqrt(w) + np.sqrt(w) / 2
        c = norm.cdf(d1) - np.exp(k) * norm.cdf(d1 - np.sqrt(w))
        conv |= bool((np.diff(np.diff(c) / np.diff(np.exp(k))) < -1e-12).any())
    return cal, conv


# ------------------------------------------------------------------ figures
# ------------------------------------------------------------------ vol scenarios: sticky-moneyness grid, PCA scores, FHS (EWMA)

GT = np.array([1 / 12, 0.25, 0.5, 1.0, 2.0])      # grid tenors
GX = np.arange(-8, 9) * 0.25                        # core nodes in standardised moneyness x = k / (0.2 sqrt T), -2 to 2
NWING, WLO, WHI, WX = 4, 0.6, 1.4, 2.5              # wing nodes per side, out to 60% / 140% of forward (the quoted range) or x = -2.5 / 2.5, whichever is wider


def _grid_row(T):
    s = 0.2 * np.sqrt(T)
    lo, hi = min(np.log(WLO), -WX * s), max(np.log(WHI), WX * s)
    return np.r_[np.linspace(lo, GX[0] * s, NWING + 1)[:-1], GX * s, np.linspace(GX[-1] * s, hi, NWING + 1)[1:]]


GKM = np.array([_grid_row(t) for t in GT])          # node log-moneyness k = ln K/F per tenor row (5 x 25): 17 core nodes plus 4 wing nodes each side
NK = GKM.shape[1]
I0 = NWING + int(np.where(np.isclose(GX, 0))[0][0])  # the ATM node
NUM = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}
VAR_TARGET, NPC_MAX, LOOK, WARM, STRESS_W, BLEND = 0.95, 8, 1000, 60, 250, 0.25   # keep PCA scores until they explain 95% of daily variance, at most 8


def n_components(ev):
    return min(NPC_MAX, int(np.searchsorted(np.cumsum(ev), VAR_TARGET - 1e-12) + 1))

FLOOR_Q = 0.25                                     # EWMA vol floor (quantile of the path)


def ois_short(date):
    """EUR OIS discount factors to 2Y in closed form: every payment date up to 2Y is a pillar."""
    t, q = quotes("EUR.OIS.ESTR", date)
    P = {}
    for ti, si in zip(t, q):
        if ti > 2 + 1e-9:
            break
        if ti < 1:
            P[ti] = 1 / (1 + si * ti)
        else:
            p = pay_times(ti)
            a = np.diff(np.r_[0.0, p])
            P[ti] = (1 - si * sum(ai * P[pi] for pi, ai in zip(p[:-1], a[:-1]))) / (1 + si * a[-1])
    tt = np.array(sorted(P))
    return Curve(tt, -np.log([P[x] for x in tt]) / tt, "flat")


def otm_n(k, w):
    """Undiscounted out-of-the-money option on a forward of 1 (put for k < 0, call otherwise): accurate when tiny."""
    sw = np.sqrt(w)
    d1 = -k / sw + sw / 2
    return np.where(k < 0, np.exp(k) * norm.cdf(-(d1 - sw)) - norm.cdf(-d1), norm.cdf(d1) - np.exp(k) * norm.cdf(d1 - sw))


def call_n(k, w):
    """Undiscounted call on a forward of 1, strike e^k, total variance w."""
    sw = np.sqrt(w)
    d1 = -k / sw + sw / 2
    return norm.cdf(d1) - np.exp(k) * norm.cdf(d1 - sw)


def grid_constraints():
    """A c <= 0 for no-arbitrage on the grid of undiscounted calls c[j, i] (tenor j, node i); b holds constants."""
    nT, nK = GKM.shape
    rows, b = [], []
    idx = lambda j, i: j * nK + i
    for j in range(nT):
        K = np.exp(GKM[j])
        r = np.zeros(nT * nK); r[idx(j, 0)] = 1 / K[0]           # slope from (0, 1) to node 0 <= slope 0..1  (convexity incl. K = 0)
        r[idx(j, 0)] += 1 / (K[1] - K[0]); r[idx(j, 1)] -= 1 / (K[1] - K[0]); rows.append(r); b.append(1 / K[0])
        for i in range(nK - 1):                                   # decreasing in strike
            r = np.zeros(nT * nK); r[idx(j, i + 1)] = 1; r[idx(j, i)] = -1; rows.append(r); b.append(0.0)
        for i in range(1, nK - 1):                                # convex in strike
            h0, h1 = K[i] - K[i - 1], K[i + 1] - K[i]
            r = np.zeros(nT * nK); r[idx(j, i - 1)] = -1 / h0; r[idx(j, i)] = 1 / h0 + 1 / h1; r[idx(j, i + 1)] = -1 / h1
            rows.append(r); b.append(0.0)
        for i in range(nK):                                       # above intrinsic
            r = np.zeros(nT * nK); r[idx(j, i)] = -1; rows.append(r); b.append(-max(1 - K[i], 0.0))
    for j in range(nT - 1):                                       # calendar: c rises with T at fixed k; the longer row
        for i in range(nK):                                       # is linear between its nodes at the shorter row's k
            k, kn = GKM[j, i], GKM[j + 1]
            m = int(np.clip(np.searchsorted(kn, k) - 1, 0, nK - 2)); a = (k - kn[m]) / (kn[m + 1] - kn[m])
            r = np.zeros(nT * nK); r[idx(j, i)] = 1; r[idx(j + 1, m)] = -(1 - a); r[idx(j + 1, m + 1)] = -a; rows.append(r); b.append(0.0)
    return np.array(rows), np.array(b)


GA, GB = grid_constraints()


def grid_ok(W, tol=1e-10):
    return bool((GA @ call_n(GKM, W).ravel() - GB <= tol).all())


def lp_repair(W):
    """Smallest change that satisfies every grid constraint, measured in vol: L1 of the call-price changes, each divided by its vega
    (a cheap far-wing option would otherwise absorb the whole repair with a huge vol move); back to total variance."""
    c = call_n(GKM, W).ravel()
    n = len(c)
    vega = np.maximum((np.sqrt(GT)[:, None] * norm.pdf(-GKM / np.sqrt(W) + np.sqrt(W) / 2)).ravel(), 1e-6)   # dc/dvol per node
    res = linprog(np.r_[1 / vega, 1 / vega], A_ub=np.hstack([GA, -GA]), b_ub=GB - GA @ c, bounds=[(0, None)] * (2 * n), method="highs")
    c2 = (c + res.x[:n] - res.x[n:]).reshape(W.shape)
    W2 = W.copy()
    for j in range(W.shape[0]):
        for i in range(W.shape[1]):
            if abs(c2[j, i] - c.reshape(W.shape)[j, i]) > 1e-14:
                k = GKM[j, i]                                     # invert the out-of-the-money price (put-call parity): exact in the deep wings
                o = max(c2[j, i] - max(1 - np.exp(k), 0.0), 1e-300)
                lo, hi = 1e-10, 25.0
                with np.errstate(divide="ignore"):
                    W2[j, i] = brentq(lambda w: np.log(otm_n(k, w)) - np.log(o), lo, hi, xtol=1e-14) if otm_n(k, lo) < o < otm_n(k, hi) else (lo if o <= otm_n(k, lo) else hi)
    return W2, float(np.abs(res.x[:n] - res.x[n:]).sum())


def vol_history(uid):
    """Daily SVI-JW fit on the vendor grid, with that day's forward; returns dates, grids W[d, j, i], check flags, ATM 1M vol, fit RMSE, flags for grids that failed a check and were repaired, fit times, largest vol change of each repair."""
    vs = pads.dataset(MK / "vol_surface", format="parquet").to_table().to_pandas()
    vs["date"] = pd.to_datetime(vs.date)
    vs = vs[vs.underlying_id == uid]
    spot = IDX[IDX.instrument_id == uid].groupby("date").close.last()
    dates, Ws, ok, atm, rm, rep, tm, rdv = [], [], [], [], [], [], [], []
    prev = None
    for d, g in vs.groupby("date"):
        if d not in spot.index:
            continue
        ois = ois_short(d)
        Ts = np.sort(g.tenor_years.unique())
        lnf = dict(zip(Ts, ois.zero(Ts) * Ts + np.log(1 - pv_divs(uid, ois, Ts, d) / spot[d])))
        gg = g.assign(T=g.tenor_years, k=np.log(g.moneyness) - g.tenor_years.map(lnf), iv=g.implied_vol)
        t0 = time.perf_counter()
        p = fit_svi_jw(gg[["T", "k", "iv"]], prev)
        tm.append(time.perf_counter() - t0)
        prev = p["x"] if len(p["x"]) == (len(prev) if prev is not None else len(p["x"])) else None
        W = np.array([svi_w(p, GKM[j], t) for j, t in enumerate(GT)])
        bad = not grid_ok(W)
        dv = 0.0
        if bad:
            W2 = lp_repair(W)[0]
            dv = float(np.abs(np.sqrt(W2 / GT[:, None]) - np.sqrt(W / GT[:, None])).max())      # largest vol change of the repair, vol units
            W = W2
        rdv.append(dv)
        dates.append(d); Ws.append(W); rm.append((p["rmse_bp"], *quote_arb(gg[["T", "k", "iv"]]))); rep.append(bad)
        ok.append((p["g_min"] >= 0, p["calendar_ok"]))
        atm.append(float(np.sqrt(svi_w(p, 0.0, GT[0]) / GT[0])))
    return pd.DatetimeIndex(dates), np.array(Ws), np.array(ok), np.array(atm), np.array(rm), np.array(rep), np.array(tm), np.array(rdv)


def var_es(pnl, wt, a=0.01):
    o = np.argsort(pnl)
    p, ww = pnl[o], wt[o]
    cw = np.cumsum(ww)
    var = -p[np.searchsorted(cw, a)]
    take = np.minimum(ww, np.maximum(a - (cw - ww), 0))
    return float(var), float(-(take * p).sum() / a)


def figures():
    F, S = {}, {}
    pct, bp = 100.0, 1e4

    # discount curve: two interpolations on the same quotes
    t, q = quotes("EUR.OIS.ESTR")
    flat, e1 = bootstrap(t, q, "flat")
    spl, e2 = bootstrap(t, q, "spline")
    tz = truth_curve("EUR")
    S["ois_err"] = max(e1, e2) * bp
    x = np.linspace(0.02, 30, 900) + 0.0137
    x = x[x < 30]
    ft = -(np.log(np.exp(-tz(x + 1e-4) * (x + 1e-4))) - np.log(np.exp(-tz(x - 1e-4) * (x - 1e-4)))) / 2e-4
    F["ois_fit"] = svg_lines([
        dict(name="Log-linear DF", x=x, y=flat.fwd(x) * pct, slot=0),
        dict(name="Cubic spline", x=x, y=spl.fwd(x) * pct, slot=1),
        dict(name="Generator truth", x=x, y=ft * pct, slot=3, dash=True)],
        unit="%", logx=True, xticks=TENOR_TICKS, label="EUR ESTR instantaneous forward curve under two interpolations")
    F["ois_par"] = svg_lines([
        dict(name="Zero rate z(t)", x=x, y=spl.zero(x) * pct, slot=1),
        dict(name="Forward f(t)", x=x, y=spl.fwd(x) * pct, slot=0, dash=True),
        dict(name="Generator forward", x=x, y=ft * pct, slot=3, dash=True),
        dict(name="Par quotes S", x=t, y=q * pct, slot=2, line=False, dots=True)],
        unit="%", logx=True, xticks=TENOR_TICKS, label="EUR ESTR par quotes against the fitted zero and forward curves")
    S["fwd_gap_bp"] = float(np.abs(spl.fwd(x) - ft).max() * bp)                       # fitted forward against the generator's, all maturities
    i10_ = int(np.argmin(np.abs(t - 10)))
    S["ois_3"] = (float(q[i10_] * pct), float(spl.zero(10.0)[0] * pct), float(spl.fwd(np.array([10.0]))[0] * pct))

    # locality: bump the 10Y quote by 1bp
    i10 = int(np.argmin(np.abs(t - 10)))
    qb = q.copy()
    qb[i10] += 1e-4
    flat_b, _ = bootstrap(t, qb, "flat")
    spl_b, _ = bootstrap(t, qb, "spline")
    x2 = np.linspace(0.3, 30, 800) + 0.011
    F["ois_local"] = svg_lines([
        dict(name="Log-linear DF", x=x2, y=(flat_b.fwd(x2) - flat.fwd(x2)) * bp, slot=0),
        dict(name="Cubic spline", x=x2, y=(spl_b.fwd(x2) - spl.fwd(x2)) * bp, slot=1)],
        unit="", zero=True, logx=True, xticks=TENOR_TICKS, label="Forward curve change after a 1bp bump of the 10Y quote")
    dfl, dsp = (flat_b.fwd(x2) - flat.fwd(x2)) * bp, (spl_b.fwd(x2) - spl.fwd(x2)) * bp
    reach = lambda a, lo, hi: float(np.abs(a[(x2 >= lo) & (x2 < hi)]).max())
    S["loc"] = dict(flat_in=reach(dfl, 7, 12), flat_out=max(reach(dfl, 0, 7), reach(dfl, 12, 31)),
                    spl_in=reach(dsp, 7, 12), spl_mid=reach(dsp, 2, 7), spl_long=reach(dsp, 12, 31))
    S["n_pillars"] = len(t)
    S["q_short"] = float(q[0] * pct)

    # PCA of daily par quote changes
    P = panel("EUR.OIS.ESTR")
    dP = (P.diff().dropna() * bp)
    ev, vec = pca(dP.values)
    ten = dP.columns.values
    names = ["Level", "Slope", "Curvature"]
    ser = []
    for kk in range(3):
        v = vec[:, kk]
        if kk == 0 and v.mean() < 0: v = -v
        if kk == 1 and v[-1] < v[0]: v = -v
        if kk == 2 and v[np.argmin(np.abs(ten - 3))] < 0: v = -v
        ser.append(dict(name=f"{names[kk]} {ev[kk] * 100:.0f}%", x=ten, y=v, slot=kk, dots=True))
    S["pca3"] = ev[:3].sum() * 100
    S["pca_shares"] = ev[:3] * 100
    S["n_days"] = len(dP)
    F["ois_pca"] = svg_lines(ser, zero=True, logx=True, xticks=TENOR_TICKS, label="Principal components of daily EUR ESTR par quote changes")

    # HS vs FHS envelopes and EWMA vol
    sig = pd.DataFrame({c: ewma_sigma(dP[c].values)[0] for c in dP.columns}, index=dP.index)
    sigT = np.array([ewma_sigma(dP[c].values)[1] for c in dP.columns])
    win = dP.iloc[-RW:]
    hs = win.values
    fhs = (win / sig.iloc[-RW:]).values * sigT
    F["envelope"] = svg_lines([
        dict(name="HS 99%", x=ten, y=np.percentile(hs, 99, axis=0), slot=0),
        dict(name="HS 1%", x=ten, y=np.percentile(hs, 1, axis=0), slot=0, dash=True),
        dict(name="FHS 99%", x=ten, y=np.percentile(fhs, 99, axis=0), slot=1),
        dict(name="FHS 1%", x=ten, y=np.percentile(fhs, 1, axis=0), slot=1, dash=True)],
        zero=True, logx=True, xticks=TENOR_TICKS, label="1-day scenario quantiles of EUR ESTR par quotes, bp")
    ri = lambda a: float(np.percentile(a, 99, axis=0)[np.argmin(np.abs(ten - 10))] - np.percentile(a, 1, axis=0)[np.argmin(np.abs(ten - 10))])
    S["env10"] = (ri(hs), ri(fhs))

    # projection curve: EURIBOR 6M with ESTR discounting
    tp, qp = quotes("EUR.IRS.EURIBOR6M")
    proj, e3 = bootstrap_proj(tp, qp, spl, 0.5)
    S["proj_err"] = e3 * bp
    x3 = np.linspace(0.5, 20, 400)
    F["proj"] = svg_lines([
        dict(name="EURIBOR 6M curve", x=x3, y=proj.simple_fwd(x3, 0.5) * pct, slot=1),
        dict(name="ESTR curve", x=x3, y=spl.simple_fwd(x3, 0.5) * pct, slot=0)],
        unit="%", logx=True, xticks=[(0.5, "6M"), (1, "1Y"), (2, "2Y"), (5, "5Y"), (10, "10Y"), (20, "20Y")],
        label="6-month forward rates projected from the two EUR curves")
    S["n_proj"] = len(tp)
    S["basis_5y"] = float(np.ravel(proj.simple_fwd(5.0, 0.5) - spl.simple_fwd(5.0, 0.5))[0] * bp)

    # basis history
    def spread(a, b, ten_y):
        pa, pb = panel(a), panel(b)
        ca, cb = pa.columns[np.argmin(np.abs(pa.columns - ten_y))], pb.columns[np.argmin(np.abs(pb.columns - ten_y))]
        return ((pa[ca] - pb[cb]) * bp).dropna()
    be, bs = spread("EUR.IRS.EURIBOR6M", "EUR.OIS.ESTR", 5), spread("SEK.IRS.STIBOR3M", "SEK.OIS.SWESTR", 5)
    S["basis_hist"] = (float(be.iloc[-1]), float(be.min()), float(be.max()), float(bs.iloc[-1]))
    F["basis"] = svg_lines([dict(name="EUR 6M vs ESTR", x=be.index, y=be.values, slot=1),
                            dict(name="SEK 3M vs SWESTR", x=bs.index, y=bs.values, slot=2)],
                           xkind="date", label="5Y IBOR swap minus 5Y OIS, bp")

    # government minus OIS
    gs = [("USD.GOVT.UST", "USD.OIS.SOFR", "UST", 0), ("EUR.GOVT.AAA", "EUR.OIS.ESTR", "EUR AAA", 1), ("SEK.GOVT.SGB", "SEK.OIS.SWESTR", "SGB", 2)]
    F["govt"] = svg_lines([dict(name=f"{n} 10Y", x=s.index, y=s.values, slot=sl) for a, b, n, sl in gs for s in [spread(a, b, 10)]],
                          xkind="date", zero=True, label="10Y government par yield minus 10Y OIS, bp")

    # equity forward: dividends vs futures
    uid = "INDEX.SX5E"
    S0 = IDX[(IDX.instrument_id == uid) & (IDX.date == T0)].close.iloc[0]
    fut = pd.DataFrame(pads.dataset(MK / "future_eod", format="parquet").to_table().to_pandas())
    fut["date"] = pd.to_datetime(fut.date)
    fut = fut[(fut.date == T0) & fut.instrument_id.str.startswith("FUT.FESX.")].copy()
    fut["exp"] = pd.to_datetime([third_friday(int(s[-6:-2]), int(s[-2:])) for s in fut.instrument_id])
    fut["T"] = (fut.exp - T0).dt.days / 365.25
    fut = fut[fut["T"] > 0.02].sort_values("T")
    r_f = spl.zero(fut["T"].values)
    q_fut = r_f - np.log(fut.settle_price.values / S0) / fut["T"].values
    xh = np.linspace(0.05, max(2.0, fut["T"].max()), 120)
    pvd = pv_divs(uid, spl, xh)
    q_div = -np.log(1 - pvd / S0) / xh
    F["eq_fwd"] = svg_lines([
        dict(name="From dividend points", x=xh, y=q_div * pct, slot=0),
        dict(name="From futures", x=fut["T"].values, y=q_fut * pct, slot=1, dots=True)],
        unit="%", xticks=[(0.25, "3M"), (0.5, "6M"), (1, "1Y"), (1.5, "18M"), (2, "2Y")],
        label="SX5E dividend yield implied by the forward, two sources")
    S["prof"] = div_profile(uid)
    S["q_true"] = PARAMS["equity"]["indices"]["SX5E"]["div_yield"] * pct
    S["q_div"] = {h_: float(np.interp(h_, xh, q_div) * pct) for h_ in (0.25, 1.0, 2.0)}
    S["q_fut"] = [(s_[-6:], float(tt), float(qq * pct)) for s_, tt, qq in zip(fut.instrument_id, fut["T"], q_fut)]
    S["div_pts_pct"] = (DIV[(DIV.underlying_id == uid) & (DIV.date == T0)].set_index("year").dividend_points / S0 * pct).round(2).to_dict()

    # dividends vs spot, rebased
    yr = T0.year + 1
    dv = DIV[(DIV.underlying_id == uid) & (DIV.year == yr)].set_index("date").dividend_points.sort_index()
    sp = IDX[IDX.instrument_id == uid].set_index("date").close.sort_index().reindex(dv.index)
    dl_ = np.log(sp).diff(); dd_ = np.log(dv).diff()
    S["div_stats"] = (float(dl_.std() * np.sqrt(252) * pct), float(dd_.std() * np.sqrt(252) * pct), float(dl_.corr(dd_)))
    F["eq_div"] = svg_lines([dict(name="Spot", x=sp.index, y=100 * sp / sp.iloc[0], slot=0),
                             dict(name=f"{yr} dividend points", x=dv.index, y=100 * dv / dv.iloc[0], slot=1)],
                            xkind="date", label=f"SX5E spot and implied {yr} dividends, rebased to 100")

    # SVI-JW fit on the vendor grid
    vs = pads.dataset(MK / "vol_surface", format="parquet").to_table().to_pandas()
    vs["date"] = pd.to_datetime(vs.date)
    vsx = vs[vs.underlying_id == uid]
    g = vsx[vsx.date == T0].copy()
    Ts = np.sort(g.tenor_years.unique())
    lnfs = {Tv: spl.zero(Tv)[0] * Tv + np.log(1 - pv_divs(uid, spl, Tv)[0] / S0) for Tv in Ts}
    g = g.assign(T=g.tenor_years, k=np.log(g.moneyness) - g.tenor_years.map(lnfs), iv=g.implied_vol)
    tz_ = truth_curve("EUR")
    S["lnf_gap"] = float(max(abs(lnfs[Tv] - (tz_(np.array([Tv]))[0] - PARAMS["equity"]["indices"]["SX5E"]["div_yield"]) * Tv) for Tv in Ts) * pct)
    p = fit_svi_jw(g[["T", "k", "iv"]])
    S["fit"] = p
    S["fit_essvi"] = fit_essvi(g[["T", "k", "iv"]])
    S["noise_bp"] = float(np.sqrt(np.mean((0.004 * g.iv) ** 2)) * bp)
    S["atm1m"] = float(g[np.isclose(g.moneyness, 1.0) & np.isclose(g["T"], 1 / 12)].iv.iloc[0] * pct)
    S["n_quotes"] = len(g)
    S["lnf2y"] = float(lnfs[Ts.max()])
    ser = []
    for slot, ten_y, nm in [(0, 7 / 365, "1W"), (1, 0.25, "3M"), (2, 2.0, "2Y")]:
        jj = int(np.argmin(np.abs(p["T"] - ten_y)))
        gg = g[np.isclose(g["T"], p["T"][jj])].sort_values("k")
        kk = np.linspace(gg.k.min() - 0.15, gg.k.max() + 0.15, 240)
        mny = np.exp(kk + lnfs[gg["T"].iloc[0]]) * 100
        w = svi_slice(p, jj, kk)
        ser.append(dict(name=nm, x=mny, y=np.sqrt(w / p["T"][jj]) * pct, slot=slot))
        ser.append(dict(name=nm + " q", x=gg.moneyness * 100, y=gg.iv * pct, slot=slot, line=False, dots=True, lab=False))
    F["svi_fit"] = F["ssvi_fit"] = svg_lines(ser, unit="%", xticks=[(50, "50"), (75, "75"), (100, "100"), (125, "125"), (150, "150")],
                              label="SX5E SVI-JW fit: lines model, dots vendor quotes; x strike in % of spot")

    # validation vs truth: the generator's true surface (ATM level x real SPX smile shape)
    tr = pd.read_parquet(TRUTH / "vol_atm.parquet")
    tr["date"] = pd.to_datetime(tr.date)
    i_t0 = int(np.searchsorted(np.sort(tr.date.unique()), np.datetime64(T0)))
    tr = tr[(tr.date == T0) & (tr["index"] == "SX5E")]
    shapes = SmileShapes(i_t0 + 1)
    S["truth"] = dict(shape_date=pd.Timestamp(tr.shape_date.iloc[0]), first_shape=pd.Timestamp(shapes.real_date[0]),
                      lib_days=int(i_t0 + 1))
    trw = lambda r, kk: shapes.w(i_t0, r.theta, r["T"], np.atleast_1d(kk))
    psi_t, err_jw, err_es, err_q = [], [], [], []
    pe = S["fit_essvi"]
    for _, r in tr.iterrows():
        j_ = int(np.argmin(np.abs(p["T"] - r["T"])))
        t_ = p["T"][j_]
        h_ = 1e-4
        psi_t.append(float((trw(r, h_) - trw(r, -h_))[0] / (2 * h_) / (2 * np.sqrt(trw(r, 0.0)[0]))))
        kq = g[np.isclose(g["T"], t_)].k.values
        vt = np.sqrt(trw(r, kq) / t_)
        err_jw.append(np.sqrt(svi_slice(p, j_, kq) / t_) - vt)
        err_q.append(g[np.isclose(g["T"], t_)].iv.values - vt)
        err_es.append(np.sqrt(essvi_w(kq, pe["theta"][j_], pe["rho"][j_], pe["eta"], pe["gamma"]) / t_) - vt)
    S["truth_rmse"] = tuple(float(np.sqrt(np.mean(np.concatenate(e) ** 2)) * bp) for e in (err_jw, err_es))     # SVI-JW, eSSVI
    S["truth_rmse_q"] = float(np.sqrt(np.mean(np.concatenate(err_q) ** 2)) * bp)                                     # the vendor quotes themselves
    psi_f = np.array([(svi_slice(p, j, 1e-4) - svi_slice(p, j, -1e-4))[()] / 2e-4 / (2 * np.sqrt(svi_slice(p, j, 0.0))) for j in range(len(p["T"]))])
    S["psi"] = (psi_f, np.array(psi_t))
    F["jw_psi"] = svg_lines([dict(name="Fitted ψ per slice", x=p["T"], y=psi_f, slot=0, dots=True),
                             dict(name="Generator ψ", x=p["T"], y=np.array(psi_t), slot=3, dash=True, dots=True)],
                            logx=True, xticks=[(7 / 365, "1W"), (1 / 12, "1M"), (0.25, "3M"), (1, "1Y"), (2, "2Y")],
                            label="SVI-JW ATM skew per expiry against the generator's true surface")

    # density
    ser = []
    for slot, ten_y, nm in [(0, 1 / 12, "1M"), (1, 1.0, "1Y")]:
        jj = int(np.argmin(np.abs(p["T"] - ten_y)))
        kk = np.linspace(-0.8, 0.5, 400)
        ser.append(dict(name=nm, x=np.exp(kk) * 100, y=density_slice(p, jj, kk), slot=slot))
    F["density"] = svg_lines(ser, xticks=[(50, "50"), (75, "75"), (100, "100"), (125, "125"), (150, "150")],
                             label="Risk-neutral density of log-moneyness from the fitted slices; x strike in % of forward")

    # surface PCA
    vsx = vsx.assign(lv=np.log(vsx.implied_vol))
    piv = vsx.pivot_table(index="date", columns=["tenor_years", "moneyness"], values="lv").sort_index()
    dV = piv.diff().dropna()
    evs, vecs = pca(dV.values)
    cols = dV.columns
    sel = np.array([np.isclose(a, 0.25) for a, _ in cols])
    mny = np.array([m for _, m in cols])[sel] * 100
    ser = []
    for kk, nm in enumerate(["Level", "Term", "Skew"]):
        v = vecs[:, kk]
        if kk == 0 and v.mean() < 0: v = -v
        vv = v[sel]
        if kk == 2 and vv[0] < vv[-1]: v, vv = -v, -vv
        ser.append(dict(name=f"PC{kk + 1} {evs[kk] * 100:.0f}%", x=mny, y=vv, slot=kk, dots=True))
    F["vol_pca"] = svg_lines(ser, zero=True, xticks=[(60, "60"), (80, "80"), (100, "100"), (120, "120"), (140, "140")],
                             label="Principal components of daily log vol changes, SX5E, shown along the 3M slice")
    S["vol_pca3"] = evs[:3].sum() * 100

    # smile dynamics after a -10% spot move (3M slice)
    jj = int(np.argmin(np.abs(p["T"] - 0.25)))
    Tj = p["T"][jj]
    lf = lnfs[Tj]
    vol = lambda kk: np.sqrt(svi_slice(p, jj, kk) / Tj)
    Kp = np.linspace(65, 125, 200)
    k_old = np.log(Kp / 100) - lf
    dl = np.log(0.9)
    skew = (vol(1e-4) - vol(-1e-4)) / 2e-4
    F["sticky"] = svg_lines([
        dict(name="Sticky strike (= before)", x=Kp, y=vol(k_old) * pct, slot=0),
        dict(name="Sticky moneyness", x=Kp, y=vol(k_old - dl) * pct, slot=1),
        dict(name="SSR 1.5", x=Kp, y=(vol(k_old - dl) + 1.5 * skew * dl) * pct, slot=2, dash=True)],
        unit="%", xticks=[(70, "70"), (80, "80"), (90, "90"), (100, "100"), (110, "110"), (120, "120")],
        label="SX5E 3M smile after spot falls 10%, under three smile dynamics; x strike in % of the old spot")
    S["skew3m"] = skew

    # ---- worked shock examples: last 250 days, largest move of each factor
    def tlab(y):
        return f"{round(y * 52)}W" if y < 0.08 else (f"{round(y * 12)}M" if y < 1 else f"{y:g}Y")
    S["ois_tenors"] = ", ".join(tlab(v) for v in t)
    S["proj_tenors"] = ", ".join(tlab(v) for v in tp)
    wd = win.index
    S["win"] = (f"{wd[0]:%d %b %Y}", f"{wd[-1]:%d %b %Y}")
    j10 = int(np.argmin(np.abs(ten - 10)))
    hs_ = int(np.argmax(np.abs(hs[:, j10])))
    S["ois_ex"] = dict(S10=float(q[i10] * pct), day=f"{wd[hs_]:%d %b %Y}", raw=float(hs[hs_, j10]),
                       sig_h=float(sig.iloc[-RW:].values[hs_, j10]), sig_now=float(sigT[j10]), fhs=float(fhs[hs_, j10]),
                       hs1=float(np.percentile(hs[:, j10], 1)), hs99=float(np.percentile(hs[:, j10], 99)),
                       fhs1=float(np.percentile(fhs[:, j10], 1)), fhs99=float(np.percentile(fhs[:, j10], 99)))
    PP = panel("EUR.IRS.EURIBOR6M")
    c5p, c5o = PP.columns[np.argmin(np.abs(PP.columns - 5))], ten[np.argmin(np.abs(ten - 5))]
    dPP = (PP.diff() * bp).reindex(wd)
    db_ = dPP[c5p] - dP.loc[wd, c5o]
    S["proj_ex"] = dict(q5=float(PP[c5p].iloc[-1] * pct), p1=float(np.nanpercentile(dPP[c5p], 1)), p99=float(np.nanpercentile(dPP[c5p], 99)),
                        b1=float(np.nanpercentile(db_, 1)), b99=float(np.nanpercentile(db_, 99)))
    gE = spread("EUR.GOVT.AAA", "EUR.OIS.ESTR", 10)
    dg = gE.diff().iloc[-RW:]
    S["govt_ex"] = dict(g=float(gE.iloc[-1]), p1=float(dg.quantile(0.01)), p99=float(dg.quantile(0.99)))
    dl2, dd2 = dl_.iloc[-RW:], dd_.iloc[-RW:]
    he = int(np.nanargmax(np.abs(dl2.values)))
    S["eq_ex"] = dict(S0=float(S0), yr=yr, D=float(dv.iloc[-1]), day=f"{dl2.index[he]:%d %b %Y}", dS=float(dl2.iloc[he] * pct),
                      dD=float(dd2.iloc[he] * pct), S1=float(S0 * np.exp(dl2.iloc[he])), D1=float(dv.iloc[-1] * np.exp(dd2.iloc[he])))


    # ---- vol scenarios: grid history, PCA, floored EWMA, stress blend, repair, example revaluation
    dts, WH, okH, atmH, rmH, repH, tmH, rdvH = vol_history(uid)
    X = np.log(WH.reshape(len(WH), -1))
    dX = np.diff(X, axis=0)
    L = LOOK
    ev, E = pca(dX[-L:])
    NPC = n_components(ev)
    E = E[:, :NPC] * np.where(E[:, :NPC].sum(0) < 0, -1, 1)
    fsc = dX @ E
    resd = dX - fsc @ E.T
    sig = np.empty((len(fsc) + 1, NPC))
    for kk in range(NPC):
        sig[:-1, kk], sig[-1, kk] = ewma_sigma(fsc[:, kk])
    flo = np.quantile(sig[-L - 1:-1], FLOOR_Q, axis=0)
    sgf = np.maximum(sig, flo)
    fF = fsc[-L:] * (sgf[-1] / sgf[-L - 1:-1])
    mATM = pd.Series(atmH, index=dts).rolling(STRESS_W).mean()
    i_end = int(np.nanargmax(mATM.values))
    fS = fsc[i_end - STRESS_W:i_end]
    W0 = WH[-1]
    X0 = np.log(W0).ravel()
    shocks = np.vstack([fF, fS]) @ E.T
    Wsc = np.exp(X0 + shocks).reshape(-1, *GKM.shape)
    wts = np.r_[np.full(L, (1 - BLEND) / L), np.full(STRESS_W, BLEND / STRESS_W)]
    bad = [i for i in range(len(Wsc)) if not grid_ok(Wsc[i])]
    rdvS = []
    for i in bad:                                                       # repair: smallest vega-weighted change in call prices
        Wr_ = lp_repair(Wsc[i])[0]
        rdvS.append(float(np.abs(np.sqrt(Wr_ / GT[:, None]) - np.sqrt(Wsc[i] / GT[:, None])).max()))
        Wsc[i] = Wr_
    rdvS = np.array(rdvS) if rdvS else np.zeros(1)
    # worked repair: the scenario whose repair moved a vol the most, the node and both vols
    if bad:
        ib = bad[int(np.argmax(rdvS))]
        Wraw = np.exp(X0 + shocks[ib]).reshape(*GKM.shape)
        dvn = np.abs(np.sqrt(Wsc[ib] / GT[:, None]) - np.sqrt(Wraw / GT[:, None]))
        jb, nb = np.unravel_index(int(np.argmax(dvn)), dvn.shape)
        nviol = int((GA @ call_n(GKM, Wraw).ravel() - GB > 1e-10).sum())
        rex = dict(T=float(GT[jb]), K=float(np.exp(GKM[jb, nb]) * pct), v0=float(np.sqrt(Wraw[jb, nb] / GT[jb]) * pct), v1=float(np.sqrt(Wsc[ib][jb, nb] / GT[jb]) * pct),
                   nviol=nviol, n_moved=int((dvn > 1e-6).sum()))
    else:
        rex = dict(T=0.0, K=0.0, v0=0.0, v1=0.0, nviol=0, n_moved=0)
    # example: short 3M 90% put, 10m EUR notional, revalued on each scenario grid (vol only)
    o3 = ois_short(T0)
    F3 = (S0 - pv_divs(uid, o3, 0.25)[0]) / o3.df(0.25)[0]
    P3 = o3.df(0.25)[0]
    kput = float(np.log(0.9 * S0 / F3))
    units = 10e6 / S0
    val = lambda Wg: -units * P3 * F3 * (call_n(kput, np.interp(kput, GKM[1], Wg[1])) - (1 - np.exp(kput)))
    V0 = val(W0)
    pnl = np.array([val(x) - V0 for x in Wsc])
    v99, e99 = var_es(pnl, wts)
    vF, eF = var_es(pnl[:L], np.full(L, 1 / L))
    F["pnl_hist"] = svg_hist(pnl / 1e3, wts, [(-v99 / 1e3, "VaR 99%", 1, "start"), (-e99 / 1e3, "ES 99%", 3, "end")], unit="k",
                             label="Weighted scenario P&L of the short 3M 90% put, thousand euro, with 99% VaR and ES marked")
    pH = np.array([val(x) - V0 for x in np.exp(X0 + fsc[-L:] @ E.T).reshape(-1, *GKM.shape)])
    vH, eH = var_es(pH, np.full(L, 1 / L))
    gnode = np.array([(val(np.exp(X0 + 1e-4 * (np.arange(X0.size) == n)).reshape(W0.shape)) - V0) / 1e-4 for n in range(X0.size)])
    res_add = float(-np.quantile(resd[-L:] @ gnode, 0.01))
    vol3 = np.sqrt(W0[1] / 0.25)
    tot = e99 + res_add
    # stability of the components: rolling 1000-day windows every 21 days against today's
    dXa = np.diff(np.log(WH.reshape(len(WH), -1)), axis=0)
    kept, cosw = [], []
    for end in range(L, len(dXa) + 1, 21):
        M = E.T @ pca(dXa[end - L:end])[1][:, :NPC]
        kept.append((np.linalg.svd(M, compute_uv=False) ** 2).mean()); cosw.append(np.abs(np.diag(M)).min())
    # largest PC1 day in the lookback, as the worked scenario
    h1 = int(np.argmax(np.abs(fsc[-L:, 0])))
    i0 = I0
    atm3 = lambda Wg: np.sqrt(Wg[1, i0] / 0.25) * pct
    S["vs"] = dict(n_days=len(dts), d0=f"{dts[0]:%d %b %Y}", fit_fail=int((~okH.all(1)).sum()), fail_by=(~okH).sum(0).tolist(), grid_fail=int(repH.sum()), repair_max=float(rdvH.max() * pct), repair_med=float(np.median(rdvH[repH]) * pct) if repH.any() else 0.0, repair_p95=float(np.percentile(rdvH[repH], 95) * pct) if repH.any() else 0.0, rmse_mean=float(rmH[:, 0].mean()), rmse_p95=float(np.percentile(rmH[:, 0], 95)), n_qcal=int((rmH[:, 1] > 0).sum()), n_qconv=int((rmH[:, 2] > 0).sum()),
                   var_target=VAR_TARGET * pct, t_fit=float(tmH.mean()), t_all=float(tmH.sum()),
                   ev=ev[:NPC] * pct, ev8=float(ev[:NPC].sum() * pct), ev_next=ev[NPC:NPC + 3] * pct, kept_min=float(min(kept)), cos_min=float(min(cosw)), n_win=len(kept), gap=float(ev[NPC - 1] / ev[NPC]), npc=NPC, npc_max=NPC_MAX, ev_first_out=float(ev[NPC] * pct), look0=f"{dts[-L]:%d %b %Y}",
                   sig_now=sig[-1], flo=flo, n_floor=int((sig[-1] < flo).sum()),
                   st0=f"{dts[i_end - STRESS_W + 1]:%d %b %Y}", st1=f"{dts[i_end]:%d %b %Y}", st_atm=float(mATM.iloc[i_end] * pct), atm_now=float(atmH[-1] * pct),
                   n_sc=len(Wsc), n_bad=len(bad), pc_expo=(gnode @ E) * sgf[-1], rs_med=float(np.median(rdvS) * pct), rs_p95=float(np.percentile(rdvS, 95) * pct), rs_max=float(rdvS.max() * pct), rex=rex, today_rep=bool(repH[-1]),
                   h1=f"{dts[-L + h1]:%d %b %Y}", f1=float(fsc[-L + h1, 0]), s1h=float(sgf[-L - 1 + h1, 0]), s1now=float(sgf[-1, 0]), f1F=float(fF[h1, 0]),
                   atm3=float(atm3(W0)), atm3h=float(atm3(Wsc[h1])), K0=float(np.exp(GKM[1, i0])), kn3=GKM[1].tolist(), kn1=GKM[0].tolist(), kn5=GKM[4].tolist(), xput=float(kput / (0.2 * 0.5)),
                   S0=float(S0), F3=float(F3), kput=kput, units=units, vol3=float(np.interp(kput, GKM[1], vol3) * pct), V0=float(V0),
                   var=v99, es=e99, varF=vF, esF=eF, varH=vH, esH=eH, res_add=res_add, tot=tot,
                   res_share=float((1 - ev[:NPC].sum()) * pct))

    # ---- market factors: every shocked quantity, its shock form, today's FHS range and one common example day
    def fhs_last(s):
        s = s.dropna(); sg, sT = ewma_sigma(s.values)
        return s.iloc[-RW:] * sT / sg[-RW:]
    def wq(x, w, q):
        o = np.argsort(x); c = np.cumsum(w[o]) / w.sum()
        return float(x[o][np.searchsorted(c, q)])
    d_ex = dl2.index[he]
    e_ois = {c: fhs_last(dP[c]) for c in (ten[np.argmin(np.abs(ten - 2))], ten[j10])}
    e_ibr = fhs_last(PP.diff()[c5p] * bp)
    e_bas = e_ibr - fhs_last(dP[c5o])
    e_spot = fhs_last(dl_) * pct
    dvy = {y_: np.log(DIV[(DIV.underlying_id == uid) & (DIV.year == y_)].set_index("date").dividend_points.sort_index()).diff() for y_ in S["div_pts_pct"]}
    e_div = fhs_last(dvy[yr]) * pct
    rng = lambda s_: (float(s_.quantile(0.01)), float(s_.quantile(0.99)), float(s_.get(d_ex, np.nan)))
    dts_i = pd.DatetimeIndex(dts)
    iv_ex = int(dts_i.get_loc(d_ex)) - 1
    W_ex = np.exp(X0 + (fsc[iv_ex] * sgf[-1] / sgf[iv_ex]) @ E.T).reshape(W0.shape)
    datm = np.array([atm3(x) for x in Wsc]) - atm3(W0)
    S["fac"] = dict(day=f"{d_ex:%d %b %Y}", ois2=rng(list(e_ois.values())[0]), ois10=rng(list(e_ois.values())[1]), ibr5=rng(e_ibr), bas5=rng(e_bas),
                    spot=rng(e_spot), div=rng(e_div), div_yrs=list(S["div_pts_pct"]), yr=yr,
                    atm=(wq(datm, wts, 0.01), wq(datm, wts, 0.99), float(atm3(W_ex) - atm3(W0))))
    KT = [(50, "50%"), (70, "70%"), (100, "100%"), (140, "140%"), (200, "200%")]
    F["vgrid"] = svg_lines([dict(name=nm, x=np.exp(GKM[j]) * 100, y=np.sqrt(W0[j] / GT[j]) * pct, slot=j % 4, dots=True)
                            for j, nm in [(0, "1M"), (1, "3M"), (3, "1Y"), (4, "2Y")]], unit="%", xticks=KT, logx=True,
                           label=f"Today's SX5E grid: implied vol at the {NK} nodes of four of the five tenors; x strike in % of forward, log scale")
    sel3 = slice(NK, 2 * NK)
    F["vpca8"] = svg_lines([dict(name=f"PC{kk + 1} {ev[kk] * pct:.0f}%", x=np.exp(GKM[1]) * 100, y=E[sel3, kk], slot=kk, dots=True) for kk in range(min(NPC, 4))],
                           zero=True, xticks=[(60, "60%"), (80, "80%"), (100, "100%"), (120, "120%"), (140, "140%")], logx=True,
                           label="The first four principal components of daily changes in log total variance on the grid, shown along the 3M row")
    a5 = pd.Series(np.abs(fsc[:, 0]), index=dts[1:]).rolling(5).mean()
    F["vewma"] = svg_lines([dict(name="|PC1 score|", x=dts[1:], y=a5.values, slot=0, cls="thin"),
                            dict(name="EWMA σ", x=dts[1:], y=sig[:-1, 0], slot=1),
                            dict(name="Floor", x=dts[1:], y=np.full(len(dts) - 1, flo[0]), slot=3, dash=True)],
                           xkind="date", label="PC1 score: 5-day average absolute change, EWMA volatility and the floor")

    # ---- worked examples for the step-by-step page
    P_ = lambda x: float(spl.df(x)[0])
    i6, i2 = int(np.argmin(np.abs(t - 0.5))), int(np.argmin(np.abs(t - 2)))
    S["ex_fit"] = dict(S6=float(q[i6] * pct), P6=P_(0.5), S2=float(q[i2] * pct), P1=P_(1.0), P2=P_(2.0),
                       S2_model=(1 - P_(2.0)) / (P_(1.0) + P_(2.0)) * pct, z10=float(spl.zero(10.0)[0] * pct), P10=P_(10.0))
    N = 100e6
    K10 = float(q[i10])
    recv = lambda c: N * (K10 * c.df(np.arange(1.0, 11.0)).sum() - (1 - c.df(10.0)[0]))
    A10 = float(spl.df(np.arange(1.0, 11.0)).sum())
    S["ex_use"] = dict(A10=A10, kr_formula=-N * A10 * 1e-4, kr=float(recv(spl_b) - recv(spl)), K10=K10 * pct)
    L5, E5 = float(np.ravel(proj.simple_fwd(5.0, 0.5))[0]), float(np.ravel(spl.simple_fwd(5.0, 0.5))[0])
    S["ex_proj"] = dict(L5=L5 * pct, E5=E5 * pct, cpn=N * 0.5 * L5 * P_(5.5), P55=P_(5.5))
    sg = S["govt_ex"]["g"] / bp
    tb = np.arange(1.0, 11.0)
    cf = np.r_[np.full(9, 2.0), 102.0]
    vb = lambda s_: float((cf * np.exp(-(spl.zero(tb) + s_) * tb)).sum())
    S["ex_govt"] = dict(s=sg * bp, V=vb(sg), V0=vb(0.0), cs01=vb(sg + 1e-4) - vb(sg))
    PV1 = float(pv_divs(uid, spl, 1.0)[0])
    F1 = (S0 - PV1) / P_(1.0)
    S["ex_fwd"] = dict(PV1=PV1, P1=P_(1.0), F1=F1, r1=float(spl.zero(1.0)[0] * pct), q1=float((spl.zero(1.0)[0] - np.log(F1 / S0)) * pct))
    j3 = int(np.argmin(np.abs(p["T"] - 0.25)))
    g3 = g[np.isclose(g["T"], p["T"][j3]) & np.isclose(g.moneyness, 0.9)].iloc[0]
    v3, psi3, p3, c3, vt3 = (float(x) for x in p["jw"][j3])
    S["ex_vol"] = dict(T=float(p["T"][j3]), k=float(g3.k), lnf=float(lnfs[p["T"][j3]]), iv=float(g3.iv * pct),
                       v=v3, psi=psi3, p=p3, c=c3, vt=vt3, atm=float(np.sqrt(v3) * pct), vmin=float(np.sqrt(vt3) * pct),
                       model=float(np.sqrt(svi_slice(p, j3, g3.k) / p["T"][j3]) * pct), rmse3=float(p["rmse_slice"][j3]))
    # interpolation example: 4M (between 3M and 6M) and 3Y (beyond the last slice), ATM
    S["ex_interp"] = dict(w3=float(svi_w(p, 0.0, 0.25)), w6=float(svi_w(p, 0.0, 0.5)), w4=float(svi_w(p, 0.0, 4 / 12)),
                          w18=float(svi_w(p, 0.0, 1.5)), w2=float(svi_w(p, 0.0, 2.0)), w3y=float(svi_w(p, 0.0, 3.0)))
    S["sticky_up"] = float((vol(dl) - vol(0.0)) * pct)
    return F, S


# ------------------------------------------------------------------ content
def pick(s):
    cls = {"Used": "use", "Check": "chk", "Not used": "no", "V2": "v2", "Stress": "chk"}.get(s, "chk")
    return f'<span class="pick {cls}">{s}</span>'


def alternatives(S):
    """Methods considered per object: one group list, (id, caption, [(method, how, evidence, status)])."""
    ref = lambda n: f'<a class="ref" href="#r{n}">[{n}]</a>'
    g = dict(
        ois=[("o-ois-int", "Interpolation for the bootstrap", [
             ("Log-linear discount factors", r"\(\ln P\) linear between pillars, forwards flat", "Robust and fully local; the usual library default. Forward curve is a staircase " + ref(3), "Check"),
             ("Linear zero rates", r"\(z\) linear between pillars", "Simple; forwards jump at pillars", "Not used"),
             ("Cubic spline on zero rates", "Natural spline through the pillar zeros", "Smooth, but non-local: a bump at one pillar moves forwards well away from it", "Used"),
             ("Monotone convex", "Hagan-West: piecewise quadratic forwards, constrained by the discrete forwards", "Built for curve construction: continuous, positive forwards, nearly local " + ref(3), "V2"),
             ("Meeting-date steps", "Forwards flat between central bank meetings up to about 2Y", "How the front end is built in practice " + ref(6) + "; needs a generator change", "V2")]),
             ("o-ois-shock", "Ways to shock a rate curve", [
             ("Par quotes, rebuilt", r"\(S_i + \Delta S_i\), re-bootstrap", "Same coordinates as the hedge instruments and the key-rate DV01", "Used"),
             ("Zero rates at vertices", r"\(z(T_v) + \Delta z(T_v)\), interpolate", "How FRTB and ISDA SIMM define rate risk factors " + ref(9) + "; result depends on the interpolation", "Check"),
             ("Factor shocks (PCA, Nelson-Siegel)", "Shock 3 factors, rebuild", "Smooth and few factors " + ref(7) + "; misses local moves", "Check"),
             ("Prescribed shapes", "Parallel, steepener, flattener, short-end up and down", "Standardised IRRBB stress scenarios " + ref(11) + "; stress testing, not VaR", "Stress")])],
        proj=[("o-proj", "How the projection curve moves against discounting", [
             ("IBOR quotes shocked, rebuilt", "Same historical day as OIS", "Consistent with the quote-space shocks of section 1", "Used"),
             ("OIS plus a basis curve", r"Shock \(b(T)\) as a separate factor", "Same result when both use day \(h\); clearer attribution", "Check"),
             ("Basis fixed", "Projection moves 1:1 with OIS", "Simplest; loses basis risk", "Not used")])],
        govt=[],
        fwd=[("o-div", "Ways to move dividends when spot moves", [
             ("Sticky cash", "Dividends fixed in points", "Right for announced, near dividends " + ref(17), "Check"),
             ("Proportional", "Dividends scale with spot", "Right for far dividends " + ref(17), "Check"),
             ("Cash to proportional blend", "Time-dependent mix", "Buehler's consistent model " + ref(17), "V2"),
             ("Own risk factor", "Historical change of each year's implied points", "Uses the data; dividend risk becomes visible", "Used")])],
        surface=[("o-fit", "Ways to fit a vol surface", [
             ("SVI-JW per expiry", "5 parameters per slice (ATM variance, ATM skew, wing slopes, minimum variance), fitted slice by slice; linear in total variance between slices", "The common desk practice for equity index " + ref(18) + "; the parameters stay readable. Not forced to be free of arbitrage; checks are logged, enforcing them is V2", "Used"),
             ("SSVI", "One ρ and φ for all expiries", "Arbitrage-free surface in closed form " + ref(18) + "; weak at short maturities", "Not used"),
             ("eSSVI, slice by slice", "ρ per expiry, bounds enforced in sequence", "Robust, simple " + ref(20) + f"; fitted alongside: {S['fit_essvi']['rmse_bp']:.0f} bp from the quotes and {S['truth_rmse'][1]:.0f} bp from the truth, as a shared η and γ cannot follow real smiles across expiries", "Not used"),
             ("eSSVI, global", "Reparametrised domain, all slices at once", "Faster, always arbitrage-free " + ref(21), "Check"),
             ("Arbitrage-free spline on call prices", "Smoothing spline in price space; convexity and calendar order as linear constraints (a quadratic program)", "Exact, flexible fit " + ref(34) + "; no parameters to shock, wings need extrapolation", "Not used"),
             ("Neural or nonparametric", "Network on top of a prior surface", "Benchmarks against SSVI; arbitrage only penalised " + ref(28), "Not used")]),
             ("o-vshock", "Ways to shock a vol surface", [
             ("Grid points", "Relative change of each (expiry, strike) vol", "Full detail; arbitrage not guaranteed; noise becomes risk", "Not used"),
             ("eSSVI parameters", r"\(\Delta\ln\theta_j\), \(\Delta\operatorname{atanh}\rho_j\), \(\Delta\ln\eta\)", "Few factors, arbitrage control, natural vega buckets; needs stable parameters day to day", "Not used"),
             ("Principal components of a fixed grid", rf"Scores of \(\Delta\ln w\) up to {VAR_TARGET * 100:.0f}% of variance (at most {NPC_MAX}) on {len(GT)} tenors \(\times\) {NK} nodes ({len(GX)} in \(\ln(K/F)/(0.2\sqrt T)\) plus wings to the quoted strikes), residual as add-on", "Standard in the literature " + ref(24) + "; any fit method can feed it; failing grids repaired by the smallest vega-weighted change in call prices", "Used"),
             ("ATM per expiry, skew held", "Shift each expiry's ATM vol", "Simple; misses skew risk, which drives the barrier", "Not used"),
             ("Vertices (SIMM, FRTB)", "Vol at fixed expiry buckets", "Regulatory sensitivities " + ref(9) + ref(13), "Check")])],
    )
    return dict(all=g["ois"] + g["proj"] + g["fwd"] + g["surface"])



REFS = [
    ("Ametrano, F. and Bianchetti, M. (2013). Everything you always wanted to know about multiple interest rate curve bootstrapping but were afraid to ask. SSRN 2219548.", "https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2219548"),
    ("Bianchetti, M. (2010). Two curves, one price. Risk. arXiv:0905.2770.", "https://arxiv.org/abs/0905.2770"),
    ("Hagan, P. and West, G. (2006). Interpolation methods for curve construction. Applied Mathematical Finance 13(2).", "https://doi.org/10.1080/13504860500396032"),
    ("Hull, J. and White, A. (1998). Incorporating volatility updating into the historical simulation method for value at risk. Journal of Risk 1(1).", None),
    ("Barone-Adesi, G., Giannopoulos, K. and Vosper, L. (1999). VaR without correlations for portfolios of derivative securities. Journal of Futures Markets 19(5).", None),
    ("CME Group. Term €STR methodology: piecewise-constant forwards between ECB meetings.", "https://www.cmegroup.com/market-data/cme-group-benchmark-administration/term-estr.html"),
    ("Litterman, R. and Scheinkman, J. (1991). Common factors affecting bond returns. Journal of Fixed Income 1(1).", None),
    ("European Central Bank. Euro area yield curves: technical notes (Svensson model).", "https://www.ecb.europa.eu/stats/financial_markets_and_interest_rates/euro_area_yield_curves/html/technical_notes.pdf"),
    ("Basel Committee. MAR33: Internal models approach, capital requirements calculation (expected shortfall, risk factors, vol surfaces).", "https://www.bis.org/basel_framework/chapter/MAR/33.htm"),
    ("Marcucci, J. and others; summary in arXiv:2511.21556 (2025): banks use additive changes for rates and spreads, multiplicative for other asset classes.", "https://arxiv.org/abs/2511.21556"),
    ("Basel Committee (2024). Recalibration of shocks for interest rate risk in the banking book.", "https://www.bis.org/bcbs/publ/d575.htm"),
    ("Displaced historical simulation for interest rates, arXiv:2605.10066 (2026).", "https://arxiv.org/abs/2605.10066"),
    ("ISDA. Standard Initial Margin Model (SIMM) methodology: vega risk factors by expiry vertex.", "https://www.isda.org/category/margin/isda-simm/"),
    ("Pritsker, M. (2006). The hidden dangers of historical simulation. Journal of Banking and Finance 30(2).", None),
    ("Bank for International Settlements (2005). Zero-coupon yield curves: technical documentation. BIS Papers 25.", "https://www.bis.org/publ/bppdf/bispap25.htm"),
    ("van Binsbergen, J., Brandt, M. and Koijen, R. (2012). On the timing and pricing of dividends. American Economic Review 102(4).", None),
    ("Buehler, H. (2010). Volatility and dividends II: consistent cash dividends. Working paper.", "https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1141877"),
    ("Gatheral, J. and Jacquier, A. (2014). Arbitrage-free SVI volatility surfaces. Quantitative Finance 14(1). arXiv:1204.0646.", "https://arxiv.org/abs/1204.0646"),
    ("Hendriks, S. and Martini, C. (2019). The extended SSVI volatility surface. Journal of Computational Finance 22(5).", None),
    ("Corbetta, J., Cohort, P., Laachir, I. and Martini, C. (2019). Robust calibration and arbitrage-free interpolation of SSVI slices. Decisions in Economics and Finance 42. arXiv:1804.04924.", "https://arxiv.org/abs/1804.04924"),
    ("Mingone, A. (2022). No arbitrage global parametrization for the eSSVI volatility surface. Quantitative Finance 22(12). arXiv:2204.00312.", "https://arxiv.org/abs/2204.00312"),
    ("Zaugg, N., Perotti, L. and Grzelak, L. (2024). Volatility parametrizations with random coefficients. arXiv:2411.04041.", "https://arxiv.org/abs/2411.04041"),
    ("Le Floc'h, F. and Koller, W. (2023). Maximum implied variance slope: practical aspects. arXiv:2304.13610.", "https://arxiv.org/abs/2304.13610"),
    ("Cont, R. and da Fonseca, J. (2002). Dynamics of implied volatility surfaces. Quantitative Finance 2(1).", None),
    ("Cont, R. and Vuletić, M. (2023). Simulation of arbitrage-free implied volatility surfaces. Applied Mathematical Finance 30(2).", None),
    ("Derman, E. (1999). Regimes of volatility. Risk, April 1999.", None),
    ("Bergomi, L. (2016). Stochastic Volatility Modeling. Chapman and Hall/CRC (skew stickiness ratio).", None),
    ("Ackerer, D., Tagasovska, N. and Vatter, T. (2020). Deep smoothing of the implied volatility surface. NeurIPS. arXiv:1906.05065.", "https://arxiv.org/abs/1906.05065"),
    ("Nelson, C. and Siegel, A. (1987). Parsimonious modeling of yield curves. Journal of Business 60(4).", None),
    ("Svensson, L. (1994). Estimating and interpreting forward interest rates: Sweden 1992-1994. NBER Working Paper 4871.", "https://www.nber.org/papers/w4871"),
    ("Breeden, D. and Litzenberger, R. (1978). Prices of state-contingent claims implicit in option prices. Journal of Business 51(4).", None),
    ("Dupire, B. (1994). Pricing with a smile. Risk 7(1).", None),
    ("Lee, R. (2004). The moment formula for implied volatility at extreme strikes. Mathematical Finance 14(3).", None),
    ("Fengler, M. (2009). Arbitrage-free smoothing of the implied volatility surface. Quantitative Finance 9(4).", "https://doi.org/10.1080/14697680802595585"),
]


def story(F, S):
    """Nine sections. Each object is explained as a lecturer would: the question it answers, the idea, the equation, today's evidence, the choice made, then what moves in a scenario. Worked arithmetic sits in details blocks."""
    ref = lambda n: f'<a class="ref" href="#r{n}">[{n}]</a>'
    refk = lambda key: ref(next(i for i, (t, _) in enumerate(REFS, 1) if t.startswith(key)))
    tag = lambda layer: f'<span class="layer {layer}">{layer}</span>'
    eq = lambda t: f'<div class="eq">\\[{T(t)}\\]</div>'
    P = lambda t: f"<p>{t}</p>"
    H = lambda t: f"<h3>{t}</h3>"
    ex = lambda t: f'<div class="ex"><p class="ex-h">Example</p>{t}</div>'
    ul = lambda *xs: "<ul>" + "".join(f"<li>{x}</li>" for x in xs) + "</ul>"
    steps = lambda *xs: '<ol class="story">' + "".join(f"<li><h4>{a}</h4>{b}</li>" for a, b in xs) + "</ol>"
    det = lambda title, *parts: f'<details class="more"><summary>{title}</summary>{"".join(parts)}</details>'
    mn = lambda v, d=0: f"{v:.{d}f}".replace("-", MINUS)
    figs = lambda *xs: f'<div class="figs">{"".join(xs)}</div>'

    def table(head, rows, cls="glance"):
        th = "".join(f'<th scope="col">{h}</th>' for h in head)
        tr = "".join('<tr><th scope="row">' + r[0] + "</th>" + "".join(f"<td>{c}</td>" for c in r[1:]) + "</tr>" for r in rows)
        return f'<table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>'

    def fig(key, layer, cap, take=""):
        tk = f'<p class="take">{take}</p>' if take else ""
        return f'<figure class="fig"><figcaption><span>{cap}</span>{tag(layer)}</figcaption>{F[key]}{tk}</figure>'

    def alts(groups):
        items = "".join(f'<h4>{cap}</h4><ul>' + "".join(f"<li><b>{a}</b> {pick(d)}<br>{b}. {c}.</li>" for a, b, c, d in rows) + "</ul>" for _, cap, rows in groups)
        return f'<details class="more alts"><summary>Choices considered, per object</summary>{items}</details>'

    A = alternatives(S)
    p, vs, tru = S["fit"], S["vs"], S["truth"]
    ef, eu, oe = S["ex_fit"], S["ex_use"], S["ois_ex"]
    ge, ew, qe, ev, ei = S["govt_ex"], S["ex_fwd"], S["eq_ex"], S["ex_vol"], S["ex_interp"]
    qf = [q for _, _, q in S["q_fut"]]
    be, loc = S["basis_hist"], S["loc"]
    q1 = S["q_div"][1.0]
    qall = qf + [q1, S["q_true"]]
    nT, nK = GKM.shape
    fc = S["fac"]
    n_rate = S["n_pillars"] + S["n_proj"]
    n_eq = 1 + len(fc["div_yrs"])
    n_fac = n_rate + n_eq + vs["npc"]
    nE, nS = len(p["T"]), S["n_quotes"] // len(p["T"])
    r2 = lambda t, d=1: f"{mn(t[0], d)} to {mn(t[1], d)}"
    ex_ = lambda t, d=1: f"{'+' if t[2] >= 0 else ''}{mn(t[2], d)}"
    inr = lambda t: "inside" if t[0] <= t[2] <= t[1] else "outside"
    TEN = {1 / 12: "1M", 0.25: "3M", 0.5: "6M", 1.0: "1Y", 2.0: "2Y"}
    inscen = lambda *ps: '<h3 class="inscen">In a scenario</h3>' + "".join(ps)
    out = {}

    # ---------------------------------------------------------------- 0 at a glance
    rows = [("EUR OIS curve (ESTR)", f"{S['n_pillars']} par swap rates", f"{S['ois_err']:.0e} bp: reprices every quote"),
            ("EURIBOR 6M curve", f"{S['n_proj']} par swap rates, discounted on ESTR", f"{S['proj_err']:.0e} bp: reprices every quote"),
            ("SX5E forward", f"spot and {len(S['div_pts_pct'])} years of dividend points", f"1Y dividend yield {q1:.2f}% against a true {S['q_true']:.2f}%"),
            ("SX5E vol surface", f"{S['n_quotes']} vendor vols", f"{p['rmse_bp']:.0f} bp against quote noise of {S['noise_bp']:.0f} bp")]
    flow = (f'<ol class="flow">'
            f'<li class="stage canonical"><div class="stage-head">{tag("canonical")}<h3>Quotes</h3></div><p>Par swap rates, index closes, dividend points, futures and the vendor vol grid, snapshot at 15:00 Stockholm.</p></li>'
            f'<li class="stage fitted"><div class="stage-head">{tag("fitted")}<h3>Fitted objects</h3></div><p>Curves, forwards and surfaces, refitted from the factors: today, and on every scenario.</p></li>'
            f'<li class="stage scenario"><div class="stage-head">{tag("scenario")}<h3>Scenarios</h3></div><p>One historical day of factor changes, rescaled to current volatility, added to today\'s factors, objects rebuilt.</p></li></ol>')
    out["glance"] = (
        P("A risk system revalues the book under many versions of tomorrow's market, and its pricers do not read quotes: a swap pricer needs a discount factor at every payment date, "
          "an option pricer a forward and a vol at its own strike and expiry. This page builds those objects from one day's quotes, and again on every scenario.")
        + flow
        + P(r"Each object is a map \(\Phi\) from a small set of market factors \(x\) to a curve, forward or surface. Today's object is \(\Phi(x_0)\). "
            r"Scenario \(h\) adds a historical change to the factors and runs the same map:")
        + eq(r"\text{object}^{(h)} = \Phi\big(x_0 + \Delta x^{\text{FHS}}(h)\big)")
        + P("Where possible the factors are the quoted numbers themselves (par swap rates, spot, dividend points), so a rebuilt object still reprices its shocked quotes. "
            "The vol surface is the exception: its quotes are too many and too noisy to shock one by one, so its factors are a few principal-component scores.")
        + P("The sections follow the dependencies: ESTR discounts everything, EURIBOR swaps are discounted on ESTR, the SX5E forward carries spot at the ESTR rate less dividends, "
            "the vol surface is fitted in moneyness against that forward, and a short put at the end uses all four for one VaR.")
        + table(["Object", "Inputs", "Fit error"], rows)
        + '<p class="flow-note">Figure tags: <span class="layer canonical">canonical</span> plots cleaned data, <span class="layer fitted">fitted</span> is computed here, '
          '<span class="layer truth">truth</span> uses the generator\'s hidden state. Conventions are the generator\'s: annual fixed legs, year fractions equal to the tenor.</p>')

    # ---------------------------------------------------------------- 1 how a scenario is built
    hl = np.log(0.5) / np.log(LAM)
    scale = oe["sig_now"] / oe["sig_h"]
    wide = S["env10"][1] > S["env10"][0]
    out["scen"] = (
        P(f"VaR needs a few hundred plausible joint moves of every factor that drives the book: here {n_rate} rate quotes, spot and {len(fc['div_yrs'])} years of dividend points, "
          f"and {vs['npc']} vol scores, {n_fac} numbers in all. Estimating their joint distribution, fat tails and crisis correlations included, is hard; historical simulation avoids it.")
        + P(r"Scenario \(h\) is one historical day. Every factor takes its own change \(\Delta x_i(h)\) from that same day, so whatever moved together that day "
            "(spot and vol, ESTR and EURIBOR) moves together in the scenario. Correlation is carried, not estimated. "
            "Its weakness is that a day from a calm year and a day from a stressed year count alike, whatever today's market looks like " + refk('Pritsker') + ".")
        + P("Filtered historical simulation (FHS) keeps the shape of each day and replaces its scale. A change is divided by the volatility of its factor on its own day "
            "and multiplied by today's, as in Hull and White " + refk('Hull') + " and Barone-Adesi et al. " + refk('Barone') + ":")
        + eq(r"\Delta x^{\text{FHS}}(h) = \Delta x(h)\,\frac{\sigma(T_0+1)}{\sigma(h)}")
        + P(r"with \(T_0\) today. Each \(\sigma\) is an exponentially weighted moving average (EWMA) of squared daily changes:")
        + eq(r"\sigma_t^2 = \lambda\,\sigma_{t-1}^2 + (1-\lambda)\,(\Delta x_{t-1})^2")
        + P(f"with \\(\\lambda = {LAM}\\), the RiskMetrics daily value: the latest squared change gets weight {(1 - LAM) * 100:.0f}% and older ones lose half their weight every {hl:.0f} days. "
            r"\(\sigma(h)\) uses changes up to \(h-1\) only, so a large move is never divided by a volatility that already contains it. "
            "EWMA has one parameter and cannot fail to estimate; GARCH per factor would add mean reversion at the cost of a fit per factor, and is a V2 cross-check.")
        + ex(f"10Y ESTR on {oe['day']}: \\(\\Delta x = {oe['raw']:+.1f}\\) bp at \\(\\sigma(h) = {oe['sig_h']:.1f}\\) bp; today \\(\\sigma(T_0+1) = {oe['sig_now']:.1f}\\) bp. "
             f"\\(\\Delta x^{{\\text{{FHS}}}} = {oe['raw']:+.1f} \\times {oe['sig_now']:.1f}/{oe['sig_h']:.1f} = {oe['fhs']:+.1f}\\) bp. "
             f"That day was {'more' if scale < 1 else 'less'} volatile than today, so its move is scaled {'down' if scale < 1 else 'up'} by {abs(1 - scale) * 100:.0f}%.")
        + P(f"Over the window, the 1% to 99% band of 10Y scenario changes is {S['env10'][0]:.1f} bp wide unfiltered and {S['env10'][1]:.1f} bp rescaled. "
            f"Today's 10Y volatility is {'above' if wide else 'below'} its average over the window, so FHS {'widens' if wide else 'narrows'} the band.")
        + P(r"The change is added to today's factor, \(x^{(h)} = x_0 \oplus \Delta x^{\text{FHS}}(h)\), and the form of \(\oplus\) depends on what the factor is:")
        + table(["Factor", "Shock", "Why this form"], [
            ("Rate quotes", r"\(S + \Delta S\), in bp", "Rates sit near zero and can be negative, where a relative change is undefined. Banks and the 2024 Basel recalibration of rate shocks use absolute changes " + refk('Marcucci') + refk('Basel Committee (2024)') + "."),
            ("Spot, dividend points", r"\(x\,e^{\Delta\ln x}\)", "Both are positive, and their moves scale with their level: a 2% day is a 2% day at any index level."),
            ("Vol scores", r"\(f + \Delta f\)", r"Scores are coordinates of \(\Delta\ln w\), so the shock is relative in total variance, which stays positive.")])
        + P(f"Rates and equity take the last {RW} days ({S['win'][0]} to {S['win'][1]}). The vol surface takes the last {LOOK} days plus a stress window, because its smaller principal components "
            "need a longer history to settle. Since correlation comes from sharing days, different day sets leave no single scenario on which to revalue a delta-hedged option; one shared lookback is the open decision R1.")
        + P(f"Each section ends with what one day does to its object: {fc['day']}, the largest SX5E move of the last {RW} days."))

    # ---------------------------------------------------------------- 2 rate curves
    spot_dn = fc["spot"][2] < 0
    bas_up = fc["bas5"][2] > 0
    out["rates"] = (
        H("ESTR: the discount curve")
        + P("A collateralised euro cash flow is discounted at the overnight rate ESTR, the rate earned on the collateral that funds it " + refk('Ametrano') + refk('Bianchetti') + ". "
            f"The market quotes ESTR through par rates of overnight index swaps, {S['n_pillars']} of them: {S['ois_tenors']}. "
            r"A pricer needs \(P(t)\) at any date, so " + f"{S['n_pillars']}" + " numbers must become a whole curve.")
        + P(r"A par rate \(S_i\) makes the swap to \(T_i\) worth zero: the fixed leg, worth \(S_i\sum_j P(j)\), equals the compounded overnight leg, worth \(1 - P(T_i)\). "
            "So each quote is one equation in discount factors (one payment under 1Y):")
        + eq(r"S_i = \frac{1 - P(T_i)}{\sum_{j=1}^{T_i} P(j)} \quad (T_i \ge 1), \qquad S_i = \frac{1/P(T_i) - 1}{T_i} \quad (T_i < 1)")
        + P(r"The unknowns are one zero rate \(z_i\) at each quote maturity (pillar) \(T_i\). A natural cubic spline through \((T_i, z_i)\) gives \(z(t)\) everywhere, and")
        + eq(r"P(t) = e^{-z(t)\,t}, \qquad f(t) = -\frac{\partial}{\partial t}\ln P(t)")
        + P(f"As many unknowns as quotes, so the curve reprices every quote: the largest error is {S['ois_err']:.0e} bp, round-off. Exactness is the point: these swaps are the hedge instruments, "
            "and a curve that missed one by a tenth of a basis point would show P&amp;L on a perfectly hedged position. Smoothing fits such as Nelson-Siegel suit bond curves, where quotes are many and noisy " + refk('Bank for International') + ". "
            "The spline links every pillar to every other, so the equations are solved together (least squares on all pillars), which also yields the Jacobian from zero-rate to par-rate risk (decision C2).")
        + P(f"Between pillars the quotes say nothing, and the interpolation decides. The generator's own curve tests that choice: its forward lies within {S['fwd_gap_bp']:.1f} bp of \\(f(t)\\) at every maturity. "
            "What it cannot see is locality: bump the 10Y quote and the spline moves forwards at 2Y and 30Y too (details), so a 10Y hedge would report risk in other buckets. "
            "Monotone convex interpolation " + refk('Hagan') + " keeps forwards smooth and nearly local; it is the recommended replacement (decision C3, V2).")
        + H("EURIBOR 6M: the projection curve")
        + P("A EURIBOR swap pays a 6-month unsecured interbank rate, which carries bank credit and liquidity and so sits above ESTR. "
            r"Since 2008 one curve cannot both discount at ESTR and project EURIBOR, so a second curve \(P_p\) projects the coupons while discounting stays on ESTR \(P\), with \(\tau = \tfrac12\):")
        + eq(r"S_i^{\text{IBOR}} = \frac{\sum_{k} \tau\, L(t_{k-1}, t_k)\, P(t_k)}{\sum_{j=1}^{T_i} P(j)}, \qquad L(s,t) = \frac{1}{\tau}\Big(\frac{P_p(s)}{P_p(t)} - 1\Big)")
        + P(f"Same spline and solve, {S['n_proj']} quotes, error {S['proj_err']:.0e} bp. "
            r"The gap between the two curves is the basis, \(b(T) = F_p(T, T+\tfrac12) - F_d(T, T+\tfrac12)\), the simple 6M forward on the projection curve minus the one on ESTR. "
            f"Today \\(b(5\\text{{Y}})\\) = {S['basis_5y']:.0f} bp. The quoted 5Y spread \\(S^{{\\text{{IBOR}}}}_{{5Y}} - S_{{5Y}}\\) has ranged from {be[1]:.0f} to {be[2]:.0f} bp ({be[0]:.0f} today): "
            "it widens and narrows on its own, which is why basis risk is worth reporting.")
        + figs(fig("ois_par", "fitted", r"EUR ESTR: par quotes \(S\), zero \(z(t)\) and forward \(f(t)\), %, with the generator's forward"),
               fig("basis", "canonical", "5Y IBOR swap rate minus 5Y OIS rate, bp"))
        + inscen(
            P(f"A scenario shocks the quotes, not the curve. All {n_rate} par rates take their bp change from day \\(h\\), rescaled, and both curves are rebuilt by the same solve:")
            + eq(r"S_i^{(h)} = S_i + \Delta S_i^{\text{FHS}}(h)")
            + P("Quotes beat zero rates or curve factors as coordinates (decision C6): the scenario curve still reprices, the coordinates are those of the key-rate DV01 so sensitivities and VaR describe the same risk, "
                "and the result does not depend on the interpolation, as a shift of zero rates would. A three-factor model would flatter on this data (details).")
            + P(r"The basis is not a factor. ESTR and EURIBOR quotes take the same day, so \(b\) moves exactly as it moved on day \(h\); a separate basis shock would count that move twice. "
                "It still gets its own line in sensitivities and the P&amp;L explain.")
            + P(f"Today, 1% to 99% of the scenario changes: 2Y ESTR {r2(fc['ois2'])} bp, 10Y ESTR {r2(fc['ois10'])} bp, 5Y EURIBOR {r2(fc['ibr5'])} bp, 5Y basis {r2(fc['bas5'])} bp. "
                f"On {fc['day']} 2Y ESTR moved {ex_(fc['ois2'])} bp, 10Y ESTR {ex_(fc['ois10'])} bp and 5Y EURIBOR {ex_(fc['ibr5'])} bp, so the 5Y basis moved {ex_(fc['bas5'])} bp, {inr(fc['bas5'])} its 1% to 99% range."
                + (" On the day equities fell most the basis widened, a stress co-movement the joint draw keeps without estimating it." if spot_dn and bas_up and inr(fc['bas5']) == "outside" else ""))
            + fig("envelope", "scenario", "EUR ESTR quotes: 1% and 99% of the scenario changes per tenor, bp, unfiltered (HS) and rescaled (FHS)"))
        + det("Details: key-rate risk, bootstrap arithmetic, government spread",
              P(f"Government bonds trade away from OIS by supply, liquidity and credit: today the 10Y EUR AAA par yield is \\(y^{{\\text{{gov}}}}_{{10Y}} = S_{{10Y}} + s\\) with \\(s\\) = {mn(ge['g'])} bp, one curve-level gap. "
                "A bond will be priced off ESTR plus its own Z-spread, the constant spread that reprices it, which separates rate risk from spread risk (decision C5, V2)."),
              P(f"A three-factor model (level, slope, curvature) would be smoother than shocking quotes, but would flatter here: the generator builds rates from a Nelson-Siegel curve, so three components explain {S['pca3']:.2f}% of daily ESTR changes, "
                "more than real curves allow " + refk('Litterman') + "."),
              P(r"The spline is not local. After a 1 bp bump of the 10Y quote, log-linear discount factors move the forward by "
                f"{loc['flat_in']:.1f} bp between 7Y and 12Y only; the spline also moves it {loc['spl_mid']:.1f} bp at 2Y to 7Y and {loc['spl_long']:.1f} bp past 12Y."),
              fig("ois_local", "fitted", r"Change in \(f(t)\), bp, after the 10Y quote + 1 bp"),
              ex(f"Receive fixed on a 10Y swap at par, \\(K\\) = {eu['K10']:.4f}%, notional 100m. Annuity \\(A = \\sum_{{j=1}}^{{10}} P(j)\\) = {eu['A10']:.4f}. "
                 f"Key-rate DV01 \\(\\approx -100\\text{{m}} \\times A \\times 1\\text{{bp}}\\) = {eu['kr_formula']:,.0f}; refitting gives {eu['kr']:,.0f}."),
              ex(f"6M: \\(S\\) = {ef['S6']:.4f}%, \\(P(0.5) = 1/(1 + 0.5 \\times {ef['S6'] / 100:.6f})\\) = {ef['P6']:.6f}. "
                 f"2Y: \\((1 - P(2))/(P(1) + P(2)) = (1 - {ef['P2']:.6f}) / ({ef['P1']:.6f} + {ef['P2']:.6f})\\) = {ef['S2_model']:.4f}%; quote {ef['S2']:.4f}%."),
              fig("govt", "canonical", "10Y government par yield minus 10Y OIS, bp", "AAA and SGB trade below OIS, UST above.")))

    # ---------------------------------------------------------------- 3 equity forward
    dp = ", ".join(f"{y}: {v:.2f}%" for y, v in S["div_pts_pct"].items())
    prof = np.asarray(S["prof"]) * 100
    T_fut = S["q_fut"][0][1]
    tick_q = 0.5 / qe["S0"] / T_fut * 100
    div_dn = fc["div"][2] < 0
    out["fwd"] = (
        P("The vol surface and every equity pricer are written in terms of the forward \\(F(T)\\), the price agreed today for the index delivered at \\(T\\). "
          r"Buying the index now and holding it to \(T\) costs \(S_0\), financed at ESTR, but the holder collects the dividends paid before \(T\) and the forward buyer does not. "
          "So the forward is spot less the value of those dividends, carried to \\(T\\):")
        + eq(r"F(T) = \frac{S_0 - \sum_{t_{Y,m} \le T} \pi_m D_Y\, P(t_{Y,m})}{P(T)}")
        + P(f"Spot is {qe['S0']:.2f}, the rate part is the ESTR curve of the previous section, and there is no repo or borrow cost in the data. The uncertain part is the dividends.")
        + P(r"We take dividends from the market rather than assume a yield. The market quotes implied dividend points \(D_Y\) for each calendar year \(Y\); as % of spot today, " + dp + ". "
            r"Within a year a profile \(\pi_m\), \(\sum_m \pi_m = 1\), measured from the history of ex-dividend points, spreads them over the months, each paid on the 15th at time \(t_{Y,m}\). "
            "On real SX5E data most dividends fall in April to June, which a flat yield would misplace by months (decision C7). "
            f"The generator pays a continuous yield, so the measured profile is flat: between {prof.min():.1f}% and {prof.max():.1f}% a month, against {100 / 12:.1f}% for an even spread.")
        + P(r"A yield is still the convenient summary. With \(r(T) = -\ln P(T)/T\), define \(q(T)\) by")
        + eq(r"F(T) = S_0\, e^{(r(T) - q(T))\,T} \quad\Longrightarrow\quad q(T) = r(T) - \frac{1}{T}\ln\frac{F(T)}{S_0}")
        + P(f"\\(q\\) is read off the forward, not put in. At 1Y, \\(F\\) = {ew['F1']:.2f} and \\(q\\) = {q1:.2f}%. Two independent checks. "
            f"Listed futures are forwards traded directly; the three nearest imply \\(q\\) from {min(qf):.2f}% to {max(qf):.2f}%. The generator's true yield is {S['q_true']:.2f}%. "
            f"All lie within {max(qall) - min(qall):.1f} points; both gaps are explained in the details.")
        + fig("eq_fwd", "fitted", "SX5E dividend yield implied by the forward, %", "The sawtooth is the monthly dividend dates.")
        + inscen(
            P(f"Spot and each year's dividend points are factors, {n_eq} in all, shocked relatively because both scale with the index:")
            + eq(r"S^{(h)} = S_0\,e^{\Delta\ln S^{\text{FHS}}(h)}, \qquad D_Y^{(h)} = D_Y\,e^{\Delta\ln D_Y^{\text{FHS}}(h)}")
            + P("Sticky cash (points fixed) is right for announced near dividends, proportional (points scale with spot) for far ones, and Buehler blends the two by maturity " + refk('Buehler') + ". "
                "We let the data decide: each year's points take their own change from day \\(h\\) (decision C8). "
                f"Their daily log changes have correlation {S['div_stats'][2]:.2f} with spot's, so they mostly follow spot, and what is left over is dividend risk, with its own line in the P&amp;L explain. "
                r"The forward is rebuilt from \(S^{(h)}\), \(D_Y^{(h)}\) and the shocked ESTR curve; \(q\) is an output and is not shocked.")
            + P(f"Today, 1% to 99% of the scenario changes: spot {r2(fc['spot'])}%, {fc['yr']} dividends {r2(fc['div'])}%. "
                f"On {fc['day']} spot moved {ex_(fc['spot'])}% ({inr(fc['spot'])} the range) and {fc['yr']} dividends {ex_(fc['div'])}% ({inr(fc['div'])})"
                + (": the dividends moved with spot almost one for one, so the forward fell with spot." if spot_dn == div_dn and abs(fc["div"][2] - fc["spot"][2]) < 0.2 * abs(fc["spot"][2]) else ".")))
        + det("Details: arithmetic, the two checks, dividend risk",
              P(f"The nearest future expires in {T_fut * 365:.0f} days and its price is quoted to an index point, which alone can move its implied yield by {tick_q:.1f} points. "
                "The dividend points sit above the true yield because the generator draws them as a noisy forecast, the yield times a random factor and a growth with the year, which is why they rise year by year."),
              ex(f"1Y: PV of dividends = {ew['PV1']:.2f}, \\(P(1)\\) = {ew['P1']:.5f}, so \\(F = ({qe['S0']:.2f} - {ew['PV1']:.2f}) / {ew['P1']:.5f}\\) = {ew['F1']:.2f}. "
                 f"\\(q = r - \\ln(F/S_0)\\) = {ew['r1']:.3f}% - {np.log(ew['F1'] / qe['S0']) * 100:.3f}% = {ew['q1']:.2f}%."),
              P(r"One point of \(D_Y\) moves every forward beyond year \(Y\) by about minus one point:"),
              eq(r"\frac{\partial F(T)}{\partial D_Y} = -\frac{\sum_m \pi_m P(t_{Y,m})}{P(T)} \approx -1 \quad (T > \text{year } Y)"),
              fig("eq_div", "canonical", "SX5E spot and next-year dividend points, rebased",
                  f"Daily log changes: vols {S['div_stats'][0]:.0f}% (spot) and {S['div_stats'][1]:.0f}% (dividends) a year.")))

    # ---------------------------------------------------------------- 4 vol surface fit
    rs = p["rmse_slice"]
    out["fit"] = (
        P(f"The pricers need a vol at any strike and expiry: the vanilla at its strike, the barrier along a path, the variance swap across all strikes. "
          f"The vendor sends {S['n_quotes']} vols \\(\\sigma_{{ij}}\\) a day, {nE} expiries \\(T_j\\) by {nS} strikes \\(K_i\\), with noise of about {S['noise_bp']:.0f} bp.")
        + P(r"Two changes of coordinates come first. Strikes are measured against the forward, \(k = \ln(K/F(T))\), so a change in rates or dividends does not move the smile; "
            "an error in the forward would show up as false skew. Vol becomes total implied variance \\(w = \\sigma_{\\text{imp}}^2 T\\), because the "
            r"no-arbitrage conditions are simplest there: at fixed \(k\), \(w\) must not fall as \(T\) grows (no calendar arbitrage), and far from the money its slope in \(k\) is at most 2, Lee's moment bound " + refk('Lee') + ".")
        + H("One smile per expiry: SVI-JW")
        + P(f"For each expiry we fit Gatheral's SVI " + refk('Gatheral') + ":")
        + eq(r"w(k) = a + b\Big(\rho\,(k - m) + \sqrt{(k - m)^2 + \sigma^2}\Big)")
        + P(r"Five parameters give a level \(a\), a tilt \(\rho\), a location \(m\), a curvature \(\sigma\) at the bottom, and wings that become straight lines in \(k\), "
            "as Lee's result requires far out. The raw parameters are hard to read and trade off against each other, so we fit the same five degrees of freedom in jump-wings (JW) form, "
            r"\((v, \psi, p, c, \tilde v)\) with \(w_0 = w(0)\), quantities a trader quotes:")
        + eq(r"v = \frac{w_0}{T},\quad \psi = \frac{w'(0)}{2\sqrt{w_0}},\quad p = \frac{b(1-\rho)}{\sqrt{w_0}},\quad c = \frac{b(1+\rho)}{\sqrt{w_0}},\quad \tilde v = \frac{\min_k w(k)}{T}")
        + P(f"At 3M: \\(v\\) = {ev['v']:.4f} (ATM vol {ev['atm']:.1f}%), \\(\\psi\\) = {ev['psi']:.3f} (ATM skew), \\(p\\) = {ev['p']:.2f} (put wing), \\(c\\) = {ev['c']:.2f} (call wing), "
            f"\\(\\tilde v\\) = {ev['vt']:.4f} (minimum vol {ev['vmin']:.1f}%). "
            "Each slice is fitted on its own, starting from yesterday's parameters, least squares in vol with equal weights:")
        + eq(r"\hat\theta_j = \arg\min_{\theta}\ \sum_i \Big(\sqrt{w(k_{ij};\theta)/T_j} - \sigma_{ij}\Big)^2")
        + P(f"Vega weights, with the 1W slice down-weighted, are the recommended refinement (decision S3). "
            f"Today the fit misses the quotes by {p['rmse_bp']:.1f} bp RMSE, about {p['rmse_bp'] / S['noise_bp']:.1f} times the quote noise. The misfit sits at the short end: 1W misses by {rs[0]:.0f} bp, "
            f"where the smile is steepest and five parameters bend least; from 6M on, no slice misses by more than {max(rs[4:]):.0f} bp (history: mean {vs['rmse_mean']:.0f} bp, 95th percentile {vs['rmse_p95']:.0f} bp over {vs['n_days']} days).")
        + P(f"The generator allows a sharper test, since its smiles are real SPX smiles with known true vols. The fit is {S['truth_rmse'][0]:.0f} bp from the truth and the quotes {S['truth_rmse_q']:.1f} bp: "
            f"about {S['truth_rmse'][0] / S['truth_rmse_q']:.0f} times as far, and that excess is the price of five parameters per expiry against real smile shapes.")
        + P("The alternative is a surface free of arbitrage by construction. eSSVI " + refk('Hendriks') + refk('Corbetta') + r" is one, but its shared \(\eta, \gamma\) fix one wing shape for all expiries, "
            f"and real smiles change shape: fitted alongside, it misses the quotes by {S['fit_essvi']['rmse_bp']:.0f} bp and the truth by {S['truth_rmse'][1]:.0f} bp. "
            "A smoothing spline on call prices " + refk('Fengler') + " fits closely but leaves no parameters to read or extrapolate. "
            "So we keep SVI-JW per expiry, the desk standard for equity indices, and check it instead of constraining it (decision S1).")
        + figs(fig("svi_fit", "fitted", "SX5E SVI-JW (lines) vs vendor quotes (dots), vol %, strike in % of spot"),
               fig("jw_psi", "truth", r"ATM skew \(\psi\) per expiry: fitted vs the generator's true surface"))
        + H("Between and beyond the quotes")
        + P("Pricers ask for strikes and expiries the vendor did not quote, where arbitrage enters most easily. The reading rules keep it out there:")
        + steps(
            ("Inside the quoted strikes", "The SVI slice itself."),
            ("Outside, in strike", r"Straight on in total variance from the last quote, with the slope clipped to Lee's bound:"
             + eq(r"w(k) = w(k_{\max}) + s\,(k - k_{\max}),\quad s = \operatorname{clip}\big(w'(k_{\max}), 0, 2\big)\ (k > k_{\max}),\ \text{and} \ s \in [-2, 0]\ \text{below}\ k_{\min}")
             + P("Lee showed that no price distribution gives a wing slope above 2; the clip enforces that.")),
            ("Between expiries", r"Each slice is first lifted, \(\tilde w_j(k) = \max_{i \le j} w_i(k)\), then \(w\) is linear in \(T\) at fixed \(k\):"
             + eq(r"w(k, T) = (1-a)\,\tilde w_j(k) + a\,\tilde w_{j+1}(k),\quad a = \frac{T - T_j}{T_{j+1} - T_j},\quad T_j \le T \le T_{j+1}")
             + P("Lifting removes any crossing of slices, and a linear blend of ordered slices stays ordered, so no calendar arbitrage appears between expiries.")))
        + P(r"Inside the quotes the slices are tested, not forced. A smile is free of butterfly arbitrage when its implied density is non-negative, which in \(w\) reads")
        + eq(r"g(k) = \Big(1 - \frac{k\,w'}{2w}\Big)^2 - \frac{w'^2}{4}\Big(\frac1w + \frac14\Big) + \frac{w''}{2} \ge 0")
        + P(r"and it is free of calendar arbitrage when \(w(k,T)\) does not fall in \(T\). "
            f"The raw fit fails one of the two on {vs['fit_fail']} of {vs['n_days']} days ({vs['fail_by'][0]} negative density, {vs['fail_by'][1]} crossing; some both), mostly crossings where the quotes themselves cross. "
            "We log these rather than enforce them; enforcing them, here or on the scenario grids, is V2. "
            f"An arbitrage-free spline correction on SVI-JW was built and removed: it brought the fit to the quote noise but needed a second solver.")
        + det("Details: JW to raw map, interpolation example, the generator's smiles",
              P(r"Before the first expiry \(w = \tilde w_1\,T/T_1\); after the last, \(w = \tilde w_n + \max(\text{last slope}, 0)\,(T - T_n)\): the last forward variance continues, floored at zero."),
              P(r"Gatheral and Jacquier (2014), with \(w = vT\) and \(\sqrt w = \sqrt{vT}\):"),
              eq(r"b = \tfrac{\sqrt w}{2}(c + p),\quad \rho = 1 - \frac{p\sqrt w}{b},\quad \beta = \rho - \frac{2\psi\sqrt w}{b},\quad \alpha = \operatorname{sgn}(\beta)\sqrt{\tfrac{1}{\beta^2} - 1}"),
              eq(r"m = \frac{(v - \tilde v)\,T}{b\big(-\rho + \operatorname{sgn}(\alpha)\sqrt{1 + \alpha^2} - \alpha\sqrt{1 - \rho^2}\big)},\quad \sigma = \alpha m,\quad a = \tilde v T - b\,\sigma\sqrt{1 - \rho^2}"),
              ex(f"ATM, between expiries: 3M \\(w\\) = {ei['w3']:.5f}, 6M {ei['w6']:.5f}, so 4M = \\(\\tfrac23\\){ei['w3']:.5f} + \\(\\tfrac13\\){ei['w6']:.5f} = {ei['w4']:.5f} (vol {np.sqrt(ei['w4'] * 3) * 100:.2f}%). "
                 f"Beyond the last expiry, 3Y: {ei['w2']:.5f} + 1 \\(\\times\\) ({ei['w2']:.5f} - {ei['w18']:.5f})/0.5 = {ei['w3y']:.5f} (vol {np.sqrt(ei['w3y'] / 3) * 100:.2f}%)."),
              P(f"The generator's smiles are real SPX smiles (from {tru['first_shape']:%d %b %Y} on; today's is {tru['shape_date']:%d %b %Y}), laid in ATM standard deviations around the simulated ATM level. "
                "Part of the residual is the vendor's 0.4% relative quote noise, which no fit removes.")))

    # ---------------------------------------------------------------- 5 vol scenarios
    evs = vs["ev"]
    pe = np.asarray(vs["pc_expo"])
    eur = lambda x: ("−" if x < 0 else "") + f"€{abs(x):,.0f}"
    top = np.argsort(-np.abs(pe))[:2]
    out["vol"] = (
        P("The fit of the previous section and the scenarios of this one do different jobs. The fit turns today's noisy quotes into one surface a pricer can read at any strike and expiry. "
          "The scenarios move that surface. They never refit SVI, and they never see an SVI parameter: they act on vols at fixed points of the surface. "
          "The reason is in what the pricers read.")
        + H("What the pricers read off the surface")
        + table(["Instrument", "Pricer", "Reads off the surface", "So the part that matters is"], [
            ("Listed option (OPT)", "Black-Scholes", r"One vol, \(\sigma(K, T)\) at its own strike and expiry", "ATM level at its expiry, plus skew if it is away from the money"),
            ("Barrier (BARRIER)", "Local-stochastic vol, Monte Carlo", "The whole surface up to expiry, turned into Dupire local vol", "Skew between spot and the barrier, and the term structure along the path"),
            ("Variance swap (VARSWAP)", "Static replication", r"The whole smile at its expiry: out-of-the-money puts and calls weighted by \(1/K^2\)", "Level and both wings; the put wing weighs most"),
            ("Volatility swap (VOLSWAP)", "Two-factor Bergomi, Monte Carlo", r"The forward variance curve \(\xi_0(T)\), from the variance-swap strip at each expiry", "The term structure of variance, ATM and wings; vol-of-vol is not on the surface and is estimated from its history"),
            ("Basket (BASKET)", "Multi-asset Monte Carlo", "Each index's vol at the basket-equivalent strike, plus a correlation matrix", "One point per index; correlation does not come from the surface"),
          ], cls="glance")
        + P("No pricer uses \\(a, b, \\rho, m, \\sigma\\) or \\(v, \\psi, p, c, \\tilde v\\). They use vols at strikes and expiries, so that is where the factors should live: "
            "a level per expiry for the vanillas, a skew for the barrier and the put wing, the wings and the term structure for the variance and vol swaps. "
            r"Two inputs are not on the surface at all: the basket's correlation, and Bergomi's vol-of-vol, which sets how far the vol swap's fair strike sits below \(\sqrt{K_{\text{var}}}\). "
            r"In V1 a scenario moves \(\xi_0\) through the shocked surface and holds vol-of-vol fixed; making vol-of-vol a factor of its own is open (SPEC B5). "
            "The pricers themselves are the next stage; the 3M put of the worked result is the one priced here.")
        + H("Sticky grid, principal components, shock")
        + P("Three steps, each simple.")
        + steps(
            ("Read every day's fit onto a fixed grid",
             P(f"{nT} tenors by {nK} nodes: {len(GX)} core nodes in standardised moneyness \\(x = \\ln(K/F)/(0.2\\sqrt T)\\) from {GX[0]:g} to {GX[-1]:g}, "
               f"plus {NWING} wing nodes each side out to {WLO * 100:.0f}% and {WHI * 100:.0f}% of the forward or \\(x = \\pm {WX}\\), whichever is wider. "
               r"A smile's width grows like \(\sqrt T\), so a fixed \(x\) sits at the same place on every smile; the wing nodes reach the quoted strikes the core misses at short tenors. "
               r"The nodes are fixed in moneyness, so when spot moves the smile moves with it (sticky moneyness, decision S5). Write \(X_d = \ln W_d\), the log total variance at the nodes on day \(d\). "
               "This is the only place the fit enters: it supplies one grid per day of history and today's grid \\(W_0\\).")),
            ("Find the few patterns the grid moves in",
             P(r"Daily changes \(\Delta X_d = X_d - X_{d-1}\), covariance over the last " + f"{LOOK}" + r" days, eigendecomposition \(\Sigma = E\Lambda E^\top\). "
               f"Keep the first \\(n\\) eigenvectors, the smallest \\(n\\) explaining at least {vs['var_target']:.0f}%, with \\(n \\le {vs['npc_max']}\\):")
             + eq(r"\Delta X_d = E f_d + \varepsilon_d, \qquad f_d = E^\top \Delta X_d")
             + P(f"The {nT * nK} nodes move together, so {vs['npc']} scores \\(f\\) carry {vs['ev8']:.1f}% of the variance" + (" (the cap binds)" if vs['ev8'] < vs['var_target'] else "")
                 + f"; the residual \\(\\varepsilon\\), {vs['res_share']:.1f}%, is charged as an add-on (Worked result). "
                 f"The first component explains {evs[0]:.0f}%, the next two {evs[1]:.0f}% and {evs[2]:.0f}%; no single level factor dominates as on the index surfaces of Cont and da Fonseca " + refk('Cont, R. and da Fonseca') + ". "
                 "The scores are the factors.")),
            ("Shock: rescale, blend, apply",
             P(f"Each score is rescaled to today's volatility with its own EWMA (\\(\\lambda = {LAM}\\)), floored at the {FLOOR_Q * 100:.0f}th percentile \\(q_i\\) of its own path, "
               "so a change from an unusually calm day is not blown up:")
             + eq(r"f_i^{\text{FHS}}(h) = f_i(h)\,\frac{\tilde\sigma_i(T_0+1)}{\tilde\sigma_i(h)}, \qquad \tilde\sigma_{t,i} = \max(\sigma_{t,i}, q_i)")
             + P(f"The last {LOOK} days, rescaled, take weight \\((1-\\beta)/{LOOK}\\) each; a stress period, the {STRESS_W} days where the {STRESS_W}-day mean of 1M ATM vol peaks "
                 f"({vs['st0']} to {vs['st1']}), not rescaled, takes \\(\\beta/{STRESS_W}\\) each, \\(\\beta = {BLEND:g}\\). Then")
             + eq(r"W^{(h)} = W_0 \odot \exp\big(E\, f^{\text{FHS}}(h)\big)")
             + P("Relative in total variance, so every node stays positive. The scenario grid is used as it comes out.")
             + ex(f"PC1 on {vs['h1']}, its largest move in the lookback: \\(f_1 = {mn(vs['f1'], 2)}\\) at \\(\\tilde\\sigma = {vs['s1h']:.3f}\\); today \\(\\tilde\\sigma = {vs['s1now']:.3f}\\), so \\(f_1^{{\\text{{FHS}}}} = {mn(vs['f1F'], 2)}\\). "
                  f"That scenario moves 3M ATM vol from {vs['atm3']:.2f}% to {vs['atm3h']:.2f}%.")))
        + figs(fig("vgrid", "fitted", "Today's grid: vol % at the nodes, strike % of forward (log scale)"),
               fig("vpca8", "fitted", f"First four of the {NUM[vs['npc']]} components, along the 3M row"),
               fig("vewma", "fitted", "PC1 score: size of the daily change, EWMA vol and the floor"))
        + H("Which factors a position uses")
        + P(r"A position's exposure to score \(i\) is its P&amp;L for a one-standard-deviation move today, \(\partial V/\partial X \cdot E_i\,\tilde\sigma_i(T_0+1)\). "
            f"For the short 3M 90% put of the worked result the largest exposures are to PC{top[0] + 1} and PC{top[1] + 1}, not to the components that explain most of the grid's variance:")
        + table(["Score", "Share of grid variance", "Put P&amp;L per 1σ today"], [(f"PC{i + 1}", f"{evs[i]:.1f}%", eur(pe[i])) for i in range(vs['npc'])], cls="glance")
        + P("A barrier or a variance swap would load on different components. The same scores serve every pricer, and each position picks up the ones it reads.")
        + inscen(
            P(f"The factors are the {vs['npc']} scores. The {nT * nK} nodes are not factors; they move only through \\(E f\\), and the {vs['res_share']:.1f}% residual is charged separately. "
              r"A pricer reads the scenario grid at the shocked forward: a vol is looked up by its moneyness \(\ln(K/F^{(h)})\), so the smile follows spot.")
            + P(f"Today, 3M ATM vol over the weighted scenario set: {r2(fc['atm'])} vol points (1% to 99%). On {fc['day']}: {ex_(fc['atm'])} vol points ({inr(fc['atm'])} the range)"
                + (", as spot fell: the spot-vol correlation comes with the shared day." if spot_dn and fc["atm"][2] > 0 else ".")))
        + H("Repair: the smallest change that passes the checks")
        + P(r"A shocked grid is a set of numbers, not a fitted smile, and nothing in \(W_0 \odot e^{E f}\) forces it to be free of arbitrage. "
            "Most pricers would not notice, but the barrier's local vol needs a non-negative density and no calendar arbitrage, so a failing grid is repaired before it is priced. "
            f"Today {vs['n_bad']} of {vs['n_sc']} scenario grids need it, and {vs['grid_fail']} of the {vs['n_days']} daily grids in the history, which are repaired the same way before the PCA sees them.")
        + P(r"The checks are linear in call prices, not in vols. With \(c\) the undiscounted call price divided by the forward at each node (" f"{nT * nK}" r" of them), every check is one row of "
            r"\[A\,c \le b:\]"
            r"calls fall with strike, at a slope between \(-1\) and 0, are convex in strike (no negative butterfly), are above intrinsic, and at a fixed \(k\) do not fall from one tenor to the next. "
            "A failing grid breaks some of these rows. The repair is the smallest change to the call prices that satisfies all of them:")
        + P(r"\[\min_{\Delta c}\ \sum_i \frac{|\Delta c_i|}{\text{vega}_i} \quad\text{subject to}\quad A\,(c + \Delta c) \le b.\]"
            r"Dividing by vega turns a price change into a vol change, \(\Delta c_i / \text{vega}_i \approx \Delta\sigma_i\), so the objective is the sum of the vol moves. "
            "Without it a cheap far-wing option would absorb the whole repair with a huge vol move. "
            "The absolute value makes it a linear programme with one exact answer, and it moves only the nodes it must: a sum of absolute values is minimised by a few large moves rather than many small ones. "
            r"The repaired prices are turned back into total variance node by node, inverting the out-of-the-money price.")
        + P(f"The largest repair today: in one scenario {vs['rex']['nviol']} rows fail; the repair moves {vs['rex']['n_moved']} of the {nT * nK} nodes, the largest at {TEN[vs['rex']['T']]} and strike {vs['rex']['K']:.0f}% of the forward, from {vs['rex']['v0']:.2f}% to {vs['rex']['v1']:.2f}% vol. "
            f"Over all repaired scenario grids the largest node moves by {vs['rs_med']:.2f} vol points at the median and {vs['rs_p95']:.2f} at the 95th percentile; over the repaired history, {vs['repair_med']:.2f} and {vs['repair_p95']:.2f}. "
)
        + P("Why this and not something simpler. Clipping each violation on its own (lift a slice to the one before it, raise a butterfly to zero) fixes one row and breaks its neighbours; "
            "a refit of SVI on every scenario grid is a nonlinear fit per scenario whose own arbitrage is logged, not enforced, so it would not guarantee a clean grid. "
            "One LP per failing grid is the shortest route that ends with every check passed. A refit of SVI on each scenario grid stays V2.")
        + det("Details: smile dynamics, stability of the components",
              P(f"Sticky moneyness (decision S5): after a 10% fall in spot, 3M ATM vol under sticky strike is {S['sticky_up']:.1f} vol points above sticky moneyness (ATM skew {S['skew3m']:.2f} per unit \\(k\\)). "
                "Equity indices sit between the two regimes " + refk('Derman') + refk('Bergomi') + "; historical simulation does not impose either, the shared day decides."),
              fig("sticky", "fitted", r"3M smile after spot \(-10\%\), strike in % of the old spot"),
              P(f"Over {vs['n_win']} rolling {LOOK}-day windows the {NUM[vs['npc']]} components keep at least {vs['kept_min'] * 100:.0f}% of today's space; the worst single direction has |cos| {vs['cos_min']:.2f} against today's. "
                f"A ninth component would add {vs['ev_first_out']:.1f}%."),
              P("Why not shock the obvious things: every node on its own gives " + f"{nT * nK}" + " correlated numbers, largely fit noise; "
                f"the SVI-JW parameters ({5 * nE} for the index) trade off against each other day to day, so their history is noisier than the surface; "
                "ATM vol per expiry with the skew held misses the skew, which drives the barrier.")))

    # ---------------------------------------------------------------- 6 worked result
    d_filt = vs["esF"] / vs["esH"] - 1
    d_str = vs["es"] / vs["esF"] - 1
    out["result"] = (
        P(f"One position puts the pieces together. It is short a 3M put struck at 90% of spot on €10m notional, \\(u\\) = {vs['units']:.0f} units, and it uses every object on the page: "
          f"ESTR for \\(P(T)\\), the forward {vs['F3']:.2f} (spot {vs['S0']:.2f}), and the 3M row of today's grid for the vol at the put's moneyness, {vs['vol3']:.1f}%. "
          r"With \(k_p = \ln(K/F)\) and \(w\) read from the 3M row at \(k_p\), put-call parity gives the put from the call:")
        + eq(r"V(W) = -u\,P(T)\,F\,\big[c(k_p, w) - (1 - e^{k_p})\big]")
        + P(f"\\(V_0\\) = {MINUS}€{abs(vs['V0']):,.0f}, a liability: we sold the option. To isolate the vol scenarios, spot, rates and dividends are held at today's values, so every P&amp;L below is vega and skew risk: "
            r"\(\Delta_h = V(W^{(h)}) - V(W_0)\), with scenario weights \(\omega_h\) from the previous section. Sort \(\Delta_{(1)} \le \Delta_{(2)} \le \dots\), let \(C_j = \sum_{i \le j} \omega_{(i)}\) and \(\alpha = 1\%\):")
        + eq(r"\text{VaR}_\alpha = -\Delta_{(j^*)},\ \ j^* = \min\{j : C_j \ge \alpha\}, \qquad \text{ES}_\alpha = -\frac1\alpha \sum_j u_j \Delta_{(j)},\ \ u_j = \min\big(\omega_{(j)}, (\alpha - C_{j-1})^+\big)")
        + P("Each step of the scenario construction changes the answer:")
        + table(["Scenario set", "99% VaR", "99% ES"], [
            (f"Last {LOOK} days, unfiltered, equal weights", f"€{vs['varH']:,.0f}", f"€{vs['esH']:,.0f}"),
            (f"Last {LOOK} days, rescaled to today, equal weights", f"€{vs['varF']:,.0f}", f"€{vs['esF']:,.0f}"),
            (f"Rescaled days plus stress window, weighted", f"€{vs['var']:,.0f}", f"€{vs['es']:,.0f}")])
        + P(f"Rescaling moves ES by {mn(d_filt * 100)}%: the vol scores are {'calmer' if d_filt < 0 else 'more volatile'} today than on the days that drive the tail. "
            f"The stress window moves it by {mn(d_str * 100)}%" + (": for this put the stressed year, unscaled, was milder than recent days rescaled to today, since the window is chosen by the level of ATM vol, not by this position's losses. " if d_str < 0 else ". ")
            + 
            r"The components leave out " + f"{vs['res_share']:.1f}" + r"% of grid moves, and the put has exposure to them, so their effect is charged to first order. With \(g_n = \partial V/\partial X_n\) at \(W_0\) "
            r"(finite difference) and \(\varepsilon_d\) the part of the daily grid change outside the components:")
        + eq(r"R = -\operatorname{quantile}_{1\%}\big(g^\top \varepsilon_d\big)_{d \in \text{last } L} ")
        + P(f"\\(R\\) = €{vs['res_add']:,.0f}, and the charge is \\(\\text{{ES}} + R\\) = €{vs['es']:,.0f} + €{vs['res_add']:,.0f} = €{vs['tot']:,.0f}, "
            f"{vs['tot'] / abs(vs['V0']) * 100:.0f}% of the premium received. Two add-ons are not in it (V2, decision R2): one for fit error, and a minimum per short option, "
            "because a far out-of-the-money short option can score almost nothing in VaR and ES while carrying gap risk.")
        + fig("pnl_hist", "scenario", "Weighted scenario P&amp;L of the put, thousand euro: share of total weight per bin, %"))

    # ---------------------------------------------------------------- 7 not built
    out["v2"] = (
        ul("Monotone convex interpolation (Hagan-West) in place of the cubic spline on zero rates (decision C3), so a quote bump stays near its pillar.",
           "A Z-spread per government bond; today only the curve-level gap (decision C5).",
           "A refit of SVI on each scenario grid; today a shocked grid is priced as it comes out of the shock and the repair.",
           "Vol-of-vol as its own risk factor for the vol swap (the daily change of a rolling estimate); today it is held fixed in scenarios and only \\(\\xi_0\\) moves. First check whether its daily changes are more than estimation noise.",
           "A GJR-GARCH(1,1) check of the floored EWMA filter on the vol scores, to test whether the single decay misses mean reversion or the leverage effect.",
           r"Add-ons for fit error (\(|\text{vega}| \times\) fit RMSE) and a minimum per short option (decision R2).",
           "A short-expiry ATM skew that stays finite as \\(T \\to 0\\), with wing slopes fitted separately and capped below Lee's bound, aimed at the 1W misfit."))

    # ---------------------------------------------------------------- 8 choices and references
    out["choices"] = alts(A["all"])
    return out


TITLES = [("glance", "At a glance"), ("scen", "How a scenario is built"), ("rates", "Rate curves"), ("fwd", "Equity forward"), ("fit", "Vol surface fit"),
          ("vol", "Vol scenarios"), ("result", "Worked result: a short 3M put"), ("v2", "Not built yet (V2)"), ("choices", "Choices and references")]


def page(F, S):
    css = (Path(__file__).parent / "writeup.css").read_text(encoding="utf-8") + (Path(__file__).parent / "curves.css").read_text(encoding="utf-8")
    body = story(F, S)
    nav = "".join(f'<a href="#{k}">{t}</a>' for k, t in TITLES)
    secs = "".join(f'<section id="{k}"><h2>{t}</h2>{body[k]}</section>' for k, t in TITLES)
    cited = []

    def renum(m):                                       # renumber references in order of first citation; drop the uncited
        n = int(m.group(1))
        if n not in cited:
            cited.append(n)
        i = cited.index(n) + 1
        return f'<a class="ref" href="#r{i}">[{i}]</a>'

    secs = re.sub(r'<a class="ref" href="#r(\d+)">\[\d+\]</a>', renum, secs)
    refs = "".join(f'<li id="r{i}">{html.escape(REFS[n - 1][0])}' + (f' <a href="{REFS[n - 1][1]}">Link</a>' if REFS[n - 1][1] else "") + "</li>" for i, n in enumerate(cited, 1))
    secs = secs[:secs.rindex("</section>")] + f'<h3 class="refs-h">References</h3><ol class="refs">{refs}</ol></section>'
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Curves and surfaces</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Schibsted+Grotesk:wght@400;500;600;700&amp;display=swap">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" crossorigin="anonymous">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js" crossorigin="anonymous"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js" crossorigin="anonymous"
  onload="renderMathInElement(document.body, {{delimiters: [{{left: '\\\\[', right: '\\\\]', display: true}}, {{left: '\\\\(', right: '\\\\)', display: false}}], throwOnError: false}})"></script>
<style>{css}</style>
</head>
<body>
<main>
<header class="top">
  <h1>Curves and surfaces</h1>
  <p class="lede">How the market objects are fitted to quotes, shocked for risk, and used in one worked VaR, with today's numbers ({T0:%d %b %Y}).</p>
  <nav aria-label="On this page">{nav}</nav>
</header>
{secs}
<footer><p>Generated by <code>scripts/build_curves_surfaces.py</code> from <code>data/canonical</code>. Companion page: <a href="how_it_works.html">how the synthetic market works</a>. Open choices: <a href="decisions.html">decisions board</a>.</p></footer>
</main>
</body>
</html>"""


CACHE = Path("data/_cache/curves_figures.pkl")


def _compute_key():
    """Hash of everything figures() depends on: the code above the content marker, the smile module, and the input data files."""
    src = Path(__file__).read_text(encoding="utf-8")
    h = hashlib.sha256(src[:src.index("# " + "-" * 66 + " content")].encode())
    h.update((Path(__file__).parents[1] / "src/randr/marketdata/smiles.py").read_bytes())
    h.update((Path(__file__).parent / "build_writeup.py").read_bytes())
    for f in sorted(p for d in (CANON, TRUTH) for p in d.rglob("*") if p.is_file()):
        st = f.stat()
        h.update(f"{f}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()


def cached_figures(force=False):
    """figures() takes about 8 minutes; reuse the last result unless the computation code or the data changed (text edits never recompute)."""
    key = _compute_key()
    if not force and CACHE.exists():
        k, F, S = pickle.loads(CACHE.read_bytes())
        if k == key:
            return F, S
    F, S = figures()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_bytes(pickle.dumps((key, F, S)))
    return F, S


def main():
    F, S = cached_figures(force="--recompute" in sys.argv)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page(F, S), encoding="utf-8")
    p = S["fit"]
    print(f"wrote {OUT}: {OUT.stat().st_size / 1e3:.0f} kB | ois err {S['ois_err']:.1e} bp, proj err {S['proj_err']:.1e} bp, "
          f"svi-jw rmse {p['rmse_bp']:.1f} bp (history mean {S['vs']['rmse_mean']:.1f}, p95 {S['vs']['rmse_p95']:.1f}; essvi {S['fit_essvi']['rmse_bp']:.1f}), vs truth {S['truth_rmse'][0]:.1f} bp (quotes {S['truth_rmse_q']:.1f}), "
          f"raw fit fails {S['vs']['fit_fail']} of {S['vs']['n_days']} days, grids failing a check {S['vs']['grid_fail']} hist / {S['vs']['n_bad']} scen, npc {S['vs']['npc']} res {S['vs']['res_share']:.1f}%, "
          f"VaR {S['vs']['var']:,.0f} ES {S['vs']['es']:,.0f}")


if __name__ == "__main__":
    main()
