"""Build reports/curves_and_surfaces.html: how curves, forwards and vol surfaces are fitted, used and shocked.

    uv run python scripts/build_curves_surfaces.py

Figures are computed here from data/canonical (illustrative fits with the generator's simplified conventions),
not by the production fitting code. Formulas are TeX, rendered by KaTeX. Styles: writeup.css + curves.css.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as pads
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

import build_writeup as bw
from randr.marketdata.simulate import ns_zero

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
            ends.append([py(y[-1]), s["name"]])
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 13)
    for yy, name in ends:
        out.append(f'<text class="lab" x="{w - R + 8}" y="{yy + 4:.1f}">{html.escape(name)}</text>')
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


def ewma_sigma(dx, lam=0.94, warm=60):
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


# ------------------------------------------------------------------ figures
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
        dict(name="Generator truth", x=x, y=ft * pct, slot=3, dash=True),
        dict(name="Par quotes", x=t, y=q * pct, slot=2, line=False, dots=True)],
        unit="%", logx=True, xticks=TENOR_TICKS, label="EUR ESTR instantaneous forward curve under two interpolations")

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
    F["ois_pca"] = svg_lines(ser, zero=True, logx=True, xticks=TENOR_TICKS, label="Principal components of daily EUR ESTR par quote changes")

    # HS vs FHS envelopes and EWMA vol
    sig = pd.DataFrame({c: ewma_sigma(dP[c].values)[0] for c in dP.columns}, index=dP.index)
    sigT = np.array([ewma_sigma(dP[c].values)[1] for c in dP.columns])
    win = dP.iloc[-250:]
    hs = win.values
    fhs = (win / sig.iloc[-250:]).values * sigT
    F["envelope"] = svg_lines([
        dict(name="HS 99%", x=ten, y=np.percentile(hs, 99, axis=0), slot=0),
        dict(name="HS 1%", x=ten, y=np.percentile(hs, 1, axis=0), slot=0, dash=True),
        dict(name="FHS 99%", x=ten, y=np.percentile(fhs, 99, axis=0), slot=1),
        dict(name="FHS 1%", x=ten, y=np.percentile(fhs, 1, axis=0), slot=1, dash=True)],
        zero=True, logx=True, xticks=TENOR_TICKS, label="1-day scenario quantiles of EUR ESTR par quotes, bp")
    c10 = ten[np.argmin(np.abs(ten - 10))]
    F["ewma"] = svg_lines([
        dict(name="|Δ 10Y|", x=dP.index, y=dP[c10].abs().rolling(5).mean(), slot=0, thin=True),
        dict(name="EWMA σ 10Y", x=sig.index, y=sig[c10], slot=1)],
        xkind="date", label="EUR ESTR 10Y daily change size and EWMA volatility, bp")
    S["sig10_now"], S["sig10_med"] = sigT[np.argmin(np.abs(ten - 10))], float(np.median(sig[c10].iloc[-250:]))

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
    S["basis_5y"] = float(np.ravel(proj.simple_fwd(5.0, 0.5) - spl.simple_fwd(5.0, 0.5))[0] * bp)

    # basis history
    def spread(a, b, ten_y):
        pa, pb = panel(a), panel(b)
        ca, cb = pa.columns[np.argmin(np.abs(pa.columns - ten_y))], pb.columns[np.argmin(np.abs(pb.columns - ten_y))]
        return ((pa[ca] - pb[cb]) * bp).dropna()
    be, bs = spread("EUR.IRS.EURIBOR6M", "EUR.OIS.ESTR", 5), spread("SEK.IRS.STIBOR3M", "SEK.OIS.SWESTR", 5)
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
    fut = fut[(fut.date == T0) & fut.instrument_id.str.startswith("FUT.SX5E.")].copy()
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

    # dividends vs spot, rebased
    yr = T0.year + 1
    dv = DIV[(DIV.underlying_id == uid) & (DIV.year == yr)].set_index("date").dividend_points.sort_index()
    sp = IDX[IDX.instrument_id == uid].set_index("date").close.sort_index().reindex(dv.index)
    F["eq_div"] = svg_lines([dict(name="Spot", x=sp.index, y=100 * sp / sp.iloc[0], slot=0),
                             dict(name=f"{yr} dividend points", x=dv.index, y=100 * dv / dv.iloc[0], slot=1)],
                            xkind="date", label=f"SX5E spot and implied {yr} dividends, rebased to 100")

    # eSSVI fit on the vendor grid
    vs = pads.dataset(MK / "vol_surface", format="parquet").to_table().to_pandas()
    vs["date"] = pd.to_datetime(vs.date)
    vsx = vs[vs.underlying_id == uid]
    g = vsx[vsx.date == T0].copy()
    Ts = np.sort(g.tenor_years.unique())
    lnfs = {Tv: spl.zero(Tv)[0] * Tv + np.log(1 - pv_divs(uid, spl, Tv)[0] / S0) for Tv in Ts}
    g = g.assign(T=g.tenor_years, k=np.log(g.moneyness) - g.tenor_years.map(lnfs), iv=g.implied_vol)
    p = fit_essvi(g[["T", "k", "iv"]])
    S["fit"] = p
    ser = []
    for slot, ten_y, nm in [(0, 1 / 12, "1M"), (1, 0.5, "6M"), (2, 2.0, "2Y")]:
        jj = int(np.argmin(np.abs(p["T"] - ten_y)))
        gg = g[np.isclose(g["T"], p["T"][jj])].sort_values("k")
        kk = np.linspace(gg.k.min() - 0.05, gg.k.max() + 0.05, 200)
        mny = np.exp(kk + lnfs[gg["T"].iloc[0]]) * 100
        w = essvi_w(kk, p["theta"][jj], p["rho"][jj], p["eta"], p["gamma"])
        ser.append(dict(name=nm, x=mny, y=np.sqrt(w / p["T"][jj]) * pct, slot=slot))
        ser.append(dict(name=nm + " q", x=gg.moneyness * 100, y=gg.iv * pct, slot=slot, line=False, dots=True, lab=False))
    F["ssvi_fit"] = svg_lines(ser, unit="%", xticks=[(60, "60"), (80, "80"), (100, "100"), (120, "120"), (140, "140")],
                              label="SX5E eSSVI fit: lines model, dots vendor quotes; x strike in % of spot")

    # validation vs truth: rho per slice
    tr = pd.read_parquet(TRUTH / "ssvi.parquet")
    tr = tr[(pd.to_datetime(tr.date) == T0) & (tr["index"] == "SX5E")]
    S["truth"] = dict(rho=float(tr.rho.iloc[0]), eta=float(tr.eta.iloc[0]), gamma=float(tr.gamma.iloc[0]))
    th_tr = tr.sort_values("tenor").theta.values if "theta" in tr else None
    F["ssvi_rho"] = svg_lines([dict(name="Fitted ρ per slice", x=p["T"], y=p["rho"], slot=0, dots=True),
                               dict(name="Generator ρ", x=p["T"], y=np.full(len(p["T"]), S["truth"]["rho"]), slot=3, dash=True)],
                              logx=True, xticks=[(7 / 365, "1W"), (1 / 12, "1M"), (0.25, "3M"), (1, "1Y"), (2, "2Y")],
                              label="eSSVI skew parameter per expiry against the generator's constant value")

    # density
    ser = []
    for slot, ten_y, nm in [(0, 1 / 12, "1M"), (1, 1.0, "1Y")]:
        jj = int(np.argmin(np.abs(p["T"] - ten_y)))
        kk = np.linspace(-0.8, 0.5, 400)
        ser.append(dict(name=nm, x=np.exp(kk) * 100, y=density(kk, p["theta"][jj], p["rho"][jj], p["eta"], p["gamma"]), slot=slot))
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
    sel2 = np.array([np.isclose(m, 1.0) for _, m in cols])
    S["vol_pca_term"] = [(float(a), float(vecs[:, 1][i])) for i, (a, m) in enumerate(cols) if sel2[i]]
    S["vol_pca3"] = evs[:3].sum() * 100

    # smile dynamics after a -10% spot move (3M slice)
    jj = int(np.argmin(np.abs(p["T"] - 0.25)))
    th, rh = p["theta"][jj], p["rho"][jj]
    Tj = p["T"][jj]
    lf = lnfs[Tj]
    vol = lambda kk: np.sqrt(essvi_w(kk, th, rh, p["eta"], p["gamma"]) / Tj)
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
    return F, S


# ------------------------------------------------------------------ content
def pick(s):
    cls = {"Used": "use", "Check": "chk", "Not used": "no", "V2": "v2", "Stress": "chk"}.get(s, "chk")
    return f'<span class="pick {cls}">{s}</span>'


def opts_table(tid, caption, rows, cols=("Method", "How", "Standard and evidence", "Here")):
    body = "".join(f'<tr><th scope="row">{a}</th><td>{b}</td><td>{c}</td><td>{pick(d)}</td></tr>' for a, b, c, d in rows)
    head = "".join(f'<th scope="col">{c}</th>' for c in cols)
    return (f'<div class="opts" role="region" aria-labelledby="{tid}" tabindex="0"><table><caption id="{tid}">{caption}</caption>'
            f'<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>')


def sections(S):
    p = S["fit"]
    tru = S["truth"]
    ref = lambda n: f'<a class="ref" href="#r{n}">[{n}]</a>'
    return [
        dict(id="ois", title="Discount curves (OIS)", lede=(
            "One curve per currency, built from overnight index swaps on ESTR, SOFR and SWESTR. It sets the time value of money for every "
            "collateralised cash flow in that currency, so every other object on this page sits on top of it. "
            "Data: par OIS quotes 1W to 30Y in <code>curve_quotes</code>, overnight fixings in <code>rate_fixings</code>."),
         blocks=[
            dict(step="Fitted", title="Bootstrap: an exact fit to the swap quotes", fig="ois_fit", layer="fitted",
                 cap="EUR ESTR instantaneous forwards on the last day, two interpolations of the same quotes",
                 tex=[r"P(t) = e^{-z(t)\,t}, \qquad f(t) = -\frac{\partial \ln P(t)}{\partial t}",
                      r"S(T) = \frac{1 - P(T)}{\sum_{j} \alpha_j P(t_j)} \quad (T \ge 1\text{Y}), \qquad S(T) = \frac{1/P(T) - 1}{T} \quad (T < 1\text{Y})",
                      r"\text{solve } S_i^{\text{model}}(z_1,\dots,z_n) = S_i^{\text{mkt}}, \quad i = 1,\dots,n"],
                 notes=[r"The unknowns are the zero rates \(z_i\) at the \(n\) quote maturities (pillars), so there are as many unknowns as quotes and the fit is exact. Here the largest repricing error is " + f"{S['ois_err']:.1e}" + r" bp. Exact bootstrapping is the standard for swap curves; smoothing fits (Nelson-Siegel-Svensson) are used for bond curves, where quotes are many and noisy (section 3).",
                        r"Between pillars an interpolation rule fills in the curve, and it decides what the forward curve \(f(t)\) looks like. The figure shows the trade-off: log-linear discount factors give a staircase of flat forwards; a cubic spline on zero rates gives a smooth curve that overshoots between pillars. Hagan and West " + ref(3) + r" designed monotone convex interpolation to get continuous, positive forwards while staying almost local.",
                        r"The system is solved for all pillars at once (a Newton solve) rather than one pillar at a time, because with a non-local rule each quote depends on every pillar. The solver's Jacobian \(\partial S/\partial z\) is reused for risk (next block).",
                        r"Real OIS curves step at central bank meetings: overnight rates only change when policy changes, so practitioners build the front end as forwards that are flat between meeting dates (CME Term €STR, SOFR curve models) " + ref(6) + r". The generator's OIS quotes come from a smooth Nelson-Siegel curve, so there are no steps to fit in this data.",
                        r"Illustration only: the fit uses the generator's simplified conventions (annual fixed leg, year fractions equal to tenor). Production uses ACT/360, T+2 settlement and payment lags."]),
            dict(step="Used", title="Discounting, carry and rate risk", fig="ois_local", layer="fitted",
                 cap="Change in the forward curve (bp) after the 10Y quote is bumped by 1bp",
                 tex=[r"V = \sum_i c_i\, P(t_i)",
                      r"\text{KR01}_i = V\big(S_i + 1\text{bp}\big) - V(S) \quad\text{(re-bootstrapped)}",
                      r"\frac{\partial V}{\partial S} = \frac{\partial V}{\partial z}\Big(\frac{\partial S}{\partial z}\Big)^{-1}"],
                 notes=[r"Every collateralised cash flow is discounted on the OIS curve of its currency. OIS discounting replaced LIBOR discounting after 2008 and is the market standard (also called CSA discounting) " + ref(1) + ref(2) + r".",
                        r"Users here: IRS fixed and floating legs, bonds (as the base for the Z-spread), option and variance swap discounting, the equity forward \(F = S e^{rT} - \dots\), and the overnight accrual on cash accounts.",
                        r"Key-rate DV01 bumps one par quote and re-bootstraps; this is the same coordinate the scenarios shock, so sensitivities and VaR agree. The Jacobian gives all key rates from one solve.",
                        r"Locality matters for that risk. With log-linear discount factors a 10Y bump only moves forwards between the 7Y and 12Y pillars. With a cubic spline it ripples along the whole curve, so a 10Y hedge would show spurious 2Y and 30Y risk."]),
            dict(step="Shocked", title="Historical changes of the par quotes, re-bootstrapped", fig="ois_pca", layer="fitted",
                 cap="First three principal components of daily ESTR par quote changes (full history)",
                 tex=[r"S_i^{(h)} = S_i(t_0) + \Delta S_i(h), \qquad \Delta S_i(h) = S_i(h) - S_i(h-1)",
                      r"\Delta S(h) = \sum_{k} a_k(h)\, e_k \qquad \text{(principal components, diagnostic)}"],
                 notes=[r"Scenario \(h\) adds the change seen on historical day \(h\) to today's quotes, and the curve is rebuilt. Shocking quotes keeps every scenario curve consistent with how the curve is built and hedged, and gives the same coordinates as the key rates above.",
                        r"Absolute (bp) changes are the convention for rates and spreads; relative changes are used for spots and vols " + ref(10) + r". Relative changes fail near zero and flip sign with negative rates, which is why the Basel Committee's 2024 recalibration of banking-book rate shocks moved to absolute shocks " + ref(11) + r". A displaced (shifted) scheme that blends the two is an active research topic " + ref(12) + r".",
                        r"FRTB internal models compute expected shortfall from historical changes of the risk factors, with curves represented at fixed vertices " + ref(9) + r". Quote pillars play that role here.",
                        r"Principal components of the changes reproduce the Litterman-Scheinkman picture " + ref(7) + r": level, slope and curvature. Here the first three explain " + f"{S['pca3']:.1f}" + r"% of daily variance (the generator is a three-factor Nelson-Siegel model, so real data would leave more residual). PCA is used as a check and as the fallback if per-pillar filtering bends the curve (section 6)."]),
         ],
         opts=[("o-ois-int", "Interpolation for the bootstrap", [
             ("Log-linear discount factors", r"\(\ln P\) linear between pillars, forwards flat", "Robust and fully local; the usual library default. Forward curve is a staircase " + ref(3), "Check"),
             ("Linear zero rates", r"\(z\) linear between pillars", "Simple; forwards jump at pillars", "Not used"),
             ("Cubic spline on zero rates", "Natural spline through the pillar zeros", "Smooth, but non-local: a bump at one pillar moves forwards everywhere (figure above)", "Not used"),
             ("Monotone convex", "Hagan-West: piecewise quadratic forwards, constrained by the discrete forwards", "Built for curve construction: continuous, positive forwards, nearly local " + ref(3), "Used"),
             ("Meeting-date steps", "Forwards flat between central bank meetings up to about 2Y", "How the front end is built in practice " + ref(6) + "; needs a generator change", "V2")]),
             ("o-ois-shock", "Ways to shock a rate curve", [
             ("Par quotes, rebuilt", r"\(S_i + \Delta S_i\), re-bootstrap", "Same coordinates as the hedge instruments and the key-rate DV01", "Used"),
             ("Zero rates at vertices", r"\(z(T_v) + \Delta z(T_v)\), interpolate", "How FRTB and ISDA SIMM define rate risk factors " + ref(9) + "; result depends on the interpolation", "Check"),
             ("Factor shocks (PCA, Nelson-Siegel)", "Shock 3 factors, rebuild", "Smooth and few factors " + ref(7) + "; misses local moves", "Check"),
             ("Prescribed shapes", "Parallel, steepener, flattener, short-end up and down", "Standardised IRRBB stress scenarios " + ref(11) + "; stress testing, not VaR", "Stress")])]),

        dict(id="proj", title="Projection curves (EURIBOR, STIBOR)", lede=(
            "A second curve per currency that projects the floating rate of a term index (EURIBOR 6M, STIBOR 3M). Term rates carry bank credit and "
            "liquidity, so they sit above the overnight curve; the gap is the basis. USD LIBOR ended in 2023, so USD has the SOFR curve only. "
            "Data: EURIBOR 6M and STIBOR 3M par swaps 1Y to 30Y, fixings."),
         blocks=[
            dict(step="Fitted", title="Second-stage bootstrap with OIS discounting", fig="proj", layer="fitted",
                 cap="6-month forward rates projected from the EURIBOR 6M curve and from the ESTR curve",
                 tex=[r"L_i = \frac{1}{\tau_i}\Big(\frac{P^{p}(t_{i-1})}{P^{p}(t_i)} - 1\Big)",
                      r"S^{\text{IRS}}(T) = \frac{\sum_i \tau_i L_i\, P^{d}(t_i)}{\sum_j \alpha_j P^{d}(t_j)}"],
                 notes=[r"\(P^d\) is the OIS discount curve from section 1, fitted first. The projection curve \(P^p\) is then solved so that every IBOR swap reprices, with cash flows still discounted on \(P^d\). This two-stage (multi-curve) construction is the post-2008 standard " + ref(1) + ref(2) + r". Largest repricing error here: " + f"{S['proj_err']:.1e}" + " bp.",
                        r"The first floating coupon is already fixed and comes from <code>rate_fixings</code>, not the curve.",
                        r"Here the 6M forward in 5 years is " + f"{S['basis_5y']:.0f}" + r" bp above the ESTR equivalent."]),
            dict(step="Used and shocked", title="Floating legs, basis as its own risk", fig="basis", layer="canonical",
                 cap="5Y IBOR swap rate minus 5Y OIS rate, bp",
                 tex=[r"S^{\text{IRS},(h)}_i = S^{\text{IRS}}_i(t_0) + \Delta S^{\text{IRS}}_i(h)",
                      r"b(T) = S^{\text{IRS}}(T) - S^{\text{OIS}}(T)"],
                 notes=[r"Used for the floating leg of the book's IRS: forwards \(L_i\) projected on \(P^p\), discounted on \(P^d\).",
                        r"Shocked like the OIS curve: the IBOR quotes take the change of the same historical day and both curves are rebuilt in order. Because both use day \(h\), the basis moves exactly as it did that day.",
                        r"For risk and the P&amp;L explain the basis \(b(T)\) is reported as its own factor, so a rate move and a basis move are separate lines. It moves independently of rates, as the figure shows."])],
         opts=[("o-proj", "How the projection curve moves against discounting", [
             ("IBOR quotes shocked, rebuilt", "Same historical day as OIS", "Consistent with the quote-space shocks of section 1", "Used"),
             ("OIS plus a basis curve", r"Shock \(b(T)\) as a separate factor", "Same result when both use day \(h\); clearer attribution", "Check"),
             ("Basis fixed", "Projection moves 1:1 with OIS", "Simplest; loses basis risk", "Not used")])]),

        dict(id="govt", title="Government curves and bond spreads", lede=(
            "Government bonds yield less or more than OIS depending on supply, liquidity and credit. A bond is priced off the OIS curve plus a spread that "
            "makes it reprice. Data: government par yields (UST, EUR AAA, SGB) in <code>curve_quotes</code>, bond prices in <code>bond_eod</code>."),
         blocks=[
            dict(step="Fitted, used and shocked", title="Z-spread over OIS per bond", fig="govt", layer="canonical",
                 cap="10Y government par yield minus 10Y OIS, bp",
                 tex=[r"P^{\text{dirty}} = \sum_i c_i\, e^{-(z^{\text{OIS}}(t_i) + s)\,t_i} \quad\Rightarrow\quad s \text{ (Z-spread)}",
                      r"z(\tau) = \beta_0 + \beta_1 \tfrac{1-e^{-\tau/\lambda_1}}{\tau/\lambda_1} + \beta_2\Big(\tfrac{1-e^{-\tau/\lambda_1}}{\tau/\lambda_1} - e^{-\tau/\lambda_1}\Big) + \beta_3\Big(\tfrac{1-e^{-\tau/\lambda_2}}{\tau/\lambda_2} - e^{-\tau/\lambda_2}\Big)",
                      r"s^{(h)} = s(t_0) + \Delta s(h)"],
                 notes=[r"Central banks fit smooth parametric curves to many bond yields: the ECB's euro area curves use the Svensson extension of Nelson-Siegel (second formula), fitted by least squares to yields after outlier removal " + ref(8) + r". That is right for describing a market, but a fitted curve does not reprice any single bond.",
                        r"For a bond we hold, its own price is the truth. The Z-spread \(s\) is the constant spread over the OIS zero curve that reprices it exactly. It splits the bond's P&amp;L into rates (OIS) and spread, and carry and roll-down are the P&amp;L from ageing with the curve held fixed.",
                        r"Shocked by the historical change of the same bond's Z-spread, in bp. A bond with too short a history falls back to the change of the government-minus-OIS spread at its maturity (figure).",
                        r"The Z-spread ignores optionality and recovery; fine for government bullets."])]),

        dict(id="fwd", title="Equity forwards and dividends", lede=(
            "The forward is the centre of each vol surface and the drift of every equity pricer. Without repo it is spot grown at the OIS rate minus "
            "the dividends paid before expiry. Data: index closes and daily ex-dividend points in <code>index_eod</code>, implied dividend points per "
            "calendar year in <code>implied_dividends</code>, futures settlements."),
         blocks=[
            dict(step="Fitted", title="Discrete dividends from implied points, checked against futures", fig="eq_fwd", layer="fitted",
                 cap="SX5E: the dividend yield the forward implies, from dividend points and from futures",
                 tex=[r"F(T) = S\,e^{r(T)T} - \sum_{t_i \le T} D_i\, e^{r(T)T - r(t_i)t_i}",
                      r"D_i = D_{Y} \cdot \pi_{m(t_i)}, \qquad \textstyle\sum_m \pi_m = 1",
                      r"q_{\text{eff}}(T) = r(T) - \tfrac1T \ln\frac{F(T)}{S}"],
                 notes=[r"\(D_Y\) is the implied dividend in index points for calendar year \(Y\); \(\pi_m\) is the share paid in month \(m\), measured from the history of ex-dividend drops. For SX5E " + f"{S['prof'][3:6].sum() * 100:.0f}" + r"% falls in April to June.",
                        r"Futures give the forward directly at four expiries a year, and put-call parity on listed options gives it at each option expiry: \(C - P = P^d(T)(F - K)\). Research uses exactly this to extract dividend strip prices " + ref(16) + r". Both serve as a check on the dividend-based forward.",
                        r"The generator pays a continuous dividend yield, so the measured monthly profile is flat and both lines measure the same yield. They still differ because the implied dividend points carry their own factor \\(d_t\\) and a 3% growth per year, and the futures carry noise. On real data the profile is seasonal and the dividend-based forward matters most around the ex-dividend months.",
                        r"No repo or borrow rate in the data: set to zero."]),
            dict(step="Used and shocked", title="Spot moves, dividends move less", fig="eq_div", layer="canonical",
                 cap="SX5E spot and the implied next-year dividend, rebased",
                 tex=[r"S^{(h)} = S(t_0)\,e^{\Delta \ln S(h)}, \qquad D_Y^{(h)} = D_Y(t_0)\,e^{\Delta \ln D_Y(h)}"],
                 notes=[r"Used in: log-moneyness \(k = \ln K/F\) for the surface, vanilla and barrier pricing, variance swap replication, basket marginals, and equity delta.",
                        r"Buehler " + ref(17) + r" shows near dividends behave like cash (announced, low volatility) and far ones like a proportion of spot, and blends from cash to proportional with maturity. The figure shows the effect: implied dividends move far less than spot.",
                        r"Here dividends are their own risk factor: each year's implied points take their own historical relative change on day \(h\), jointly with spot. That keeps whatever spot-dividend co-movement the data has, and gives dividends their own line in the explain."])],
         opts=[("o-div", "Ways to move dividends when spot moves", [
             ("Sticky cash", "Dividends fixed in points", "Right for announced, near dividends " + ref(17), "Check"),
             ("Proportional", "Dividends scale with spot", "Right for far dividends " + ref(17), "Check"),
             ("Cash to proportional blend", "Time-dependent mix", "Buehler's consistent model " + ref(17), "V2"),
             ("Own risk factor", "Historical change of each year's implied points", "Uses the data; dividend risk becomes visible", "Used")])]),

        dict(id="surface", title="Vol surfaces (eSSVI)", lede=(
            "One surface per index and day: total implied variance \(w(k, T) = \sigma^2 T\) as a function of log-moneyness and expiry. "
            "Data: a vendor grid of 9 expiries (1W to 2Y) by 16 strikes (60% to 140% of spot) in <code>vol_surface</code>, and listed option settlements."),
         blocks=[
            dict(step="Fitted", title="eSSVI: few parameters, no arbitrage by construction", fig="ssvi_fit", layer="fitted",
                 cap="SX5E on the last day: eSSVI lines against vendor quotes (dots)",
                 tex=[r"w(k,\theta_T) = \frac{\theta_T}{2}\Big(1 + \rho_T\varphi_T k + \sqrt{(\varphi_T k + \rho_T)^2 + 1 - \rho_T^2}\Big)",
                      r"\varphi_T = \frac{\eta}{\theta_T^{\gamma}(1+\theta_T)^{1-\gamma}}, \qquad k = \ln\frac{K}{F(T)}",
                      r"\theta_T\varphi_T(1+|\rho_T|) < 4, \quad \theta_T\varphi_T^2(1+|\rho_T|) \le 4, \quad \theta_T \uparrow \text{in } T",
                      r"\min \sum_{j,k} \omega_{jk}\big(\sigma^{\text{model}}_{jk} - \sigma^{\text{mkt}}_{jk}\big)^2"],
                 notes=[r"SVI, a five-parameter smile per expiry, is the most common practitioner parametrisation for equity index smiles. SSVI (Gatheral and Jacquier " + ref(18) + r") ties all expiries together with one ATM variance \(\theta_T\) per expiry and a shared skew \(\rho\). eSSVI (Hendriks and Martini " + ref(19) + r") lets \(\rho\) vary with expiry, which mainly improves short maturities.",
                        r"Arbitrage-free by construction: the first two inequalities rule out butterfly arbitrage (negative densities) and a rising \(\theta_T\) with the eSSVI crossing condition rules out calendar arbitrage. Corbetta et al. " + ref(20) + r" calibrate slice by slice inside these bounds; Mingone " + ref(21) + r" reparametrises the domain so the whole surface is calibrated in one go.",
                        r"Here: \(\theta_j, \rho_j\) per expiry, shared \(\eta, \gamma\), 1W slice down-weighted. RMSE " + f"{p['rmse_bp']:.0f}" + r" vol bp against quote noise of about 0.4% of vol. Bounds: " + f"{p['but1']:.2f}" + r" and " + f"{p['but2']:.2f}" + r" against 4, calendar " + ("holds" if p["calendar_ok"] else "fails") + r" on a dense grid.",
                        r"The forward \(F(T)\) comes from section 4; the vendor quoted strikes against spot, so each quote is converted to \(k\) first."]),
            dict(step="Checked", title="eSSVI nests the generator", fig="ssvi_rho", layer="truth",
                 cap="Fitted skew per expiry against the generator's constant ρ",
                 tex=[r"\rho_T = \rho \;\;\forall T \;\Rightarrow\; \text{eSSVI} = \text{SSVI}"],
                 notes=[r"The generator draws one SSVI surface per day with a single \(\rho\) (" + f"{tru['rho']:.2f}" + r" for SX5E on the last day; \(\eta = " + f"{tru['eta']:.2f}" + r"\), \(\gamma = " + f"{tru['gamma']:.2f}" + r"\); fitted \(\eta = " + f"{p['eta']:.2f}" + r"\), \(\gamma = " + f"{p['gamma']:.2f}" + r"\)). A flat fitted \(\rho_T\) is the validation; deviations come from quote noise and from the different forward convention.",
                        r"Known limits for real data: the shortest expiries fit worst, wing slopes are tied to the ATM shape (three parameters per slice), and event-driven W-shaped smiles are out of reach " + ref(22) + r". These go to V2."]),
            dict(step="Used", title="Prices, densities and model inputs", fig="density", layer="fitted",
                 cap="Risk-neutral density of the fitted 1M and 1Y slices; x strike in % of forward",
                 tex=[r"g(k) = \Big(1 - \frac{k\,w'}{2w}\Big)^2 - \frac{w'^2}{4}\Big(\frac1w + \frac14\Big) + \frac{w''}{2}, \qquad p(k) = \frac{g(k)}{\sqrt{2\pi w}}\, e^{-d_-^2/2}",
                      r"\sigma^2_{\text{loc}}(k, T) = \frac{\partial_T w}{g(k)}",
                      r"K_{\text{var}}(T) = \frac{2}{T}\int_0^\infty \frac{O(K,T)}{P^d(T)\,K^2}\, dK, \qquad \xi_0(T) = \partial_T\big(T K_{\text{var}}(T)\big)"],
                 notes=[r"Vanillas (Black-Scholes) read \(\sigma(K, T)\) directly at their own strike and expiry; the surface supplies every point between and beyond the grid.",
                        r"The barrier's SLV model needs local volatility (Dupire, second formula), which takes derivatives of \(w\). On SSVI they are smooth and analytic; on a raw grid they blow up. \(g(k) \ge 0\) is the butterfly condition; lowest value here " + f"{p['g_min']:.3f}" + r".",
                        r"The variance swap integrates out-of-the-money prices \(O\) over all strikes, so it depends on the wings beyond 60% and 140%. eSSVI wings are linear in \(k\), as Lee's moment formula requires, but practical slope bounds are much tighter than Lee's " + ref(23) + r". The Bergomi vol swap starts from the forward variance curve \(\xi_0(T)\) built from those variance swap strikes.",
                        r"Basket marginals: each index's vol at the basket's own strike and expiry."]),
            dict(step="Shocked", title="Shock the parameters, not the grid", fig="vol_pca", layer="canonical",
                 cap="Principal components of daily log vol changes on the SX5E grid, along the 3M slice",
                 tex=[r"\theta_j^{(h)} = \theta_j e^{\Delta \ln \theta_j(h)}, \qquad \rho_j^{(h)} = \tanh\!\big(\operatorname{atanh}\rho_j + \Delta \operatorname{atanh}\rho_j(h)\big), \qquad \eta^{(h)} = \eta\, e^{\Delta \ln \eta(h)}"],
                 notes=[r"Implied vol surfaces move in a few patterns. Cont and da Fonseca " + ref(24) + r" found that a level factor dominates, with term-structure and skew factors behind it. The SX5E grid shows the same: three components explain " + f"{S['vol_pca3']:.0f}" + r"% of daily variance, with level first.",
                        r"FRTB requires vol risk across both strike and expiry " + ref(9) + r". Shocking 144 grid points independently does that but can create arbitrage and turns quote noise into risk. Shocking the eSSVI parameters covers level and term (\(\theta_j\)), skew (\(\rho_j\)) and smile (\(\eta\)) with about 20 numbers per index.",
                        r"The transforms keep each parameter valid: \(\theta\) positive, \(\rho\) inside \((-1, 1)\). A shocked surface can still leave the no-arbitrage region; shocking in Mingone's reparametrisation " + ref(21) + r" keeps it inside. Cont and Vuletić " + ref(25) + r" instead reweight scenarios to penalise arbitrage.",
                        r"Constant expiry: each scenario shocks the 1M, 3M, ... parameters, then each trade reads its own remaining maturity."]),
            dict(step="Smile dynamics", title="What stays fixed when spot moves", fig="sticky", layer="fitted",
                 cap="SX5E 3M smile after a 10% fall in spot, under three rules; x strike in % of the old spot",
                 tex=[r"\text{sticky strike: } \sigma(K) \text{ fixed}, \qquad \text{sticky moneyness: } \sigma(K/F) \text{ fixed}",
                      r"\mathcal R = \frac{d\sigma_{\text{ATM}}/d\ln S}{\partial\sigma/\partial \ln K\,|_{\text{ATM}}}"],
                 notes=[r"Derman " + ref(26) + r" named the regimes: sticky strike (a strike keeps its vol), sticky moneyness or delta (the smile moves with spot). Bergomi's skew stickiness ratio \(\mathcal R\) puts them on one scale: 0 is sticky moneyness, 1 sticky strike, 2 the local vol prediction for short maturities.",
                        r"Equity indices sit between: Bergomi reports \(\mathcal R \approx 1.5\) from a month to a few years " + ref(27) + r", and studies find values above 2 at very short maturities. The rule changes delta: sticky moneyness adds a skew term, \(\Delta = \Delta_{BS} + \text{vega}\cdot \partial\sigma/\partial S\).",
                        r"Historical simulation does not impose a rule. Shocking eSSVI parameters in \(k = \ln K/F\) and moving spot on the same day reproduces whatever \(\mathcal R\) the history had: the base is sticky moneyness, and the leverage effect enters through the joint \(\Delta\ln\theta\). The risk page reports sticky strike and sticky moneyness deltas side by side."])],
         opts=[("o-fit", "Ways to fit a vol surface", [
             ("Raw SVI per expiry", "5 parameters per slice, then arbitrage repair", "The common desk practice for equity index", "Check"),
             ("SSVI", "One ρ and φ for all expiries", "Arbitrage-free surface in closed form " + ref(18) + "; weak at short maturities", "Not used"),
             ("eSSVI, slice by slice", "ρ per expiry, bounds enforced in sequence", "Robust, simple " + ref(20), "Used"),
             ("eSSVI, global", "Reparametrised domain, all slices at once", "Faster, always arbitrage-free " + ref(21), "Check"),
             ("Neural or nonparametric", "Network on top of a prior surface", "Benchmarks against SSVI; arbitrage only penalised " + ref(28), "Not used")]),
             ("o-vshock", "Ways to shock a vol surface", [
             ("Grid points", "Relative change of each (expiry, strike) vol", "Full detail; arbitrage not guaranteed; noise becomes risk", "Not used"),
             ("eSSVI parameters", r"\(\Delta\ln\theta_j\), \(\Delta\operatorname{atanh}\rho_j\), \(\Delta\ln\eta\)", "Few factors, arbitrage control, natural vega buckets", "Used"),
             ("Principal components", "Shock 3 factors of the grid changes", "Standard in the literature " + ref(24) + "; drops index-specific moves", "Check"),
             ("ATM per expiry, skew held", "Shift each expiry's ATM vol", "Simple; misses skew risk, which drives the barrier", "Not used"),
             ("Vertices (SIMM, FRTB)", "Vol at fixed expiry buckets", "Regulatory sensitivities " + ref(9) + ref(13), "Check")])]),
    ]


FHS_ROWS = [
    ("OIS and IBOR quotes", "Par swap rate per pillar", r"Absolute, \(\Delta S\) in bp", "Rebuild both curves"),
    ("Basis", r"\(S^{\text{IRS}} - S^{\text{OIS}}\)", "Absolute bp", "Implied by the two above, reported separately"),
    ("Bond spread", "Z-spread per bond", "Absolute bp", "Fallback: govt minus OIS at the same maturity"),
    ("Equity spot", "Index close", r"Relative, \(\Delta\ln S\)", ""),
    ("Dividends", "Implied points per year", r"Relative, \(\Delta\ln D_Y\)", ""),
    ("Vol level and term", r"\(\theta_j\) per expiry", r"Relative, \(\Delta\ln\theta_j\)", "Constant expiry"),
    ("Skew and smile", r"\(\rho_j\), \(\eta\)", r"\(\Delta\operatorname{atanh}\rho\), \(\Delta\ln\eta\)", "Stays inside the valid range"),
    ("FX", "EURSEK, USDSEK", r"Relative, \(\Delta\ln X\)", "EURUSD derived, so the triangle holds"),
]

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
]


def page(F, S):
    tag = lambda layer: f'<span class="layer {layer}">{layer}</span>'
    css = (Path(__file__).parent / "writeup.css").read_text(encoding="utf-8") + (Path(__file__).parent / "curves.css").read_text(encoding="utf-8")
    ref = lambda n: f'<a class="ref" href="#r{n}">[{n}]</a>'
    secs = sections(S)
    nav = "".join(f'<a href="#{s["id"]}">{s["title"]}</a>' for s in secs)
    h = [f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Curves and surfaces: fitted, used, shocked</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Schibsted+Grotesk:wght@400;500;600;700&display=swap">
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
  <p class="lede">How the book's rate curves, equity forwards and vol surfaces are fitted to market data, what uses them, and how the risk scenarios shock them. Methods follow industry practice and the literature cited in brackets; figures are computed from the canonical data on {T0:%d %b %Y}.</p>
  <nav aria-label="On this page"><a href="#pipeline">Pipeline</a>{nav}<a href="#together">Shocks together</a><a href="#refs">References</a></nav>
</header>

<section id="pipeline">
  <h2>Pipeline</h2>
  <p class="sec-lede">Every object is rebuilt from quotes, never stored as a curve and nudged. That makes the same code serve today's market, every risk scenario and every sensitivity bump.</p>
  <ol class="flow">
    <li class="stage canonical"><div class="stage-head">{tag("canonical")}<h3>Quotes</h3></div><code>data/canonical/market</code><p>Par swap rates, government yields, bond prices, index levels, dividend points, futures, the vendor vol grid.</p><p class="who">Cleaned, one value per key and day.</p></li>
    <li class="stage fitted"><div class="stage-head">{tag("fitted")}<h3>Fitted objects</h3></div><code>curves, forwards, surfaces</code><p>Discount and projection curves, Z-spreads, dividend schedules and forwards, eSSVI parameters.</p><p class="who">Read by every pricer.</p></li>
    <li class="stage scenario"><div class="stage-head">{tag("scenario")}<h3>Scenarios</h3></div><code>quotes + Δ(day h)</code><p>250 historical days of changes, optionally rescaled by volatility (FHS), added to today's inputs, then refitted.</p><p class="who">Read by revaluation, VaR and ES.</p></li>
  </ol>
  <p class="flow-note">Figure tags: <span class="layer canonical">canonical</span> plots the cleaned data directly, <span class="layer fitted">fitted</span> is computed on this page from it, <span class="layer truth">truth</span> uses the generator's hidden state for validation. The fits here are illustrations with the generator's simplified conventions, not the production code.</p>
  <div class="opts" role="region" aria-labelledby="o-sum" tabindex="0"><table><caption id="o-sum">Summary</caption>
  <thead><tr><th scope="col">Object</th><th scope="col">Fitted to</th><th scope="col">Fitted as</th><th scope="col">Used by</th><th scope="col">Shocked through</th></tr></thead><tbody>
  <tr><th scope="row"><a href="#ois">OIS curve</a></th><td>OIS par swaps 1W to 30Y</td><td>Exact bootstrap, monotone convex</td><td>All discounting, cash accrual, forwards</td><td>Par quotes, absolute bp</td></tr>
  <tr><th scope="row"><a href="#proj">Projection curve</a></th><td>IBOR par swaps, fixings</td><td>Second-stage bootstrap on OIS discounting</td><td>IRS floating legs</td><td>IBOR quotes, same day as OIS</td></tr>
  <tr><th scope="row"><a href="#govt">Bond spread</a></th><td>Bond dirty price</td><td>Z-spread over OIS</td><td>Bonds</td><td>Z-spread, absolute bp</td></tr>
  <tr><th scope="row"><a href="#fwd">Equity forward</a></th><td>Spot, dividend points; futures as check</td><td>Discrete dividends, seasonal profile</td><td>Every equity pricer, surface moneyness</td><td>Spot and dividends, relative</td></tr>
  <tr><th scope="row"><a href="#surface">Vol surface</a></th><td>Vendor grid; listed options as check</td><td>eSSVI, arbitrage-free</td><td>Vanillas, SLV, Bergomi, variance swap, basket</td><td>eSSVI parameters</td></tr>
  </tbody></table></div>
</section>
"""]
    for s in secs:
        h.append(f'<section id="{s["id"]}"><h2>{s["title"]}</h2><p class="sec-lede">{s["lede"]}</p>')
        for b in s["blocks"]:
            eqs = "".join(f'<div class="eq">\\[{T(t)}\\]</div>' for t in b["tex"])
            notes = "".join(f"<li>{n}</li>" for n in b["notes"])
            h.append(f"""<article class="block">
  <div class="model"><p class="step">{b['step']}</p><h3>{b['title']}</h3>{eqs}<ul class="notes">{notes}</ul></div>
  <figure class="fig"><figcaption><span>{b['cap']}</span>{tag(b['layer'])}</figcaption>{F[b['fig']]}</figure>
</article>""")
        for o in s.get("opts", []):
            h.append(opts_table(*o))
        h.append("</section>")

    rows = "".join(f'<tr><th scope="row">{a}</th><td>{b}</td><td>{c}</td><td>{d}</td></tr>' for a, b, c, d in FHS_ROWS)
    eq_ewma = T(r"\sigma_i^2(t) = \lambda\,\sigma_i^2(t-1) + (1-\lambda)\,\Delta x_i(t)^2, \qquad \lambda = 0.94")
    eq_fhs = T(r"z_i(h) = \frac{\Delta x_i(h)}{\sigma_i(h)}, \qquad \Delta x_i^{\text{FHS}}(h) = z_i(h)\,\sigma_i(t_0)")
    h.append(f"""<section id="together">
  <h2>Shocks together</h2>
  <p class="sec-lede">The scenario set is 250 historical days. All factors take their change from the same day \\(h\\), which is the only thing that carries correlation (spot with vol, rates with basis, equity with FX) into historical simulation. Filtered historical simulation (FHS) then rescales each change to today's volatility.</p>
  <article class="block">
    <div class="model"><p class="step">Filtered historical simulation</p><h3>Yesterday's moves at today's volatility</h3>
      <div class="eq">\\[{eq_ewma}\\]</div>
      <div class="eq">\\[{eq_fhs}\\]</div>
      <ul class="notes">
        <li>Hull and White {ref(4)} rescale each historical change by the ratio of current to historical volatility (EWMA or GARCH); Barone-Adesi et al. {ref(5)} filter with GARCH and keep the same-day residual vectors, so correlation is carried without being estimated. For a 1-day horizon the two coincide {ref(14)}.</li>
        <li>\\(\\lambda = 0.94\\) is the RiskMetrics daily decay. The filter starts at the beginning of the data and only the last 250 residuals are used.</li>
        <li>Plain historical simulation reacts slowly: a calm window after a volatile year still carries the volatile year's moves, and vice versa {ref(14)}. FHS fixes the level but assumes the standardised residuals are stable.</li>
        <li>Today the 10Y EWMA volatility is {S['sig10_now']:.1f} bp a day against a median of {S['sig10_med']:.1f} bp over the window.</li>
      </ul></div>
    <figure class="fig"><figcaption><span>EUR ESTR 10Y: size of daily changes (5-day average) and EWMA volatility, bp</span>{tag("fitted")}</figcaption>{F['ewma']}</figure>
  </article>
  <article class="block">
    <div class="model"><p class="step">Effect on the scenarios</p><h3>HS and FHS side by side</h3>
      <ul class="notes">
        <li>The figure shows the 1st and 99th percentile of the 250 one-day scenario changes per pillar, plain (HS) and filtered (FHS). Where today's volatility is below the window's average, FHS shrinks the scenarios, and the other way round.</li>
        <li>Each pillar is rescaled by its own volatility. If neighbouring pillars get very different factors the scenario curve can kink; the check is the smoothness of the shocked forward curve, and the fallback is to filter principal components instead.</li>
        <li>Regulatory context: FRTB internal models use 97.5% expected shortfall on historical changes over a 10-day horizon with liquidity-horizon scaling {ref(9)}. Here the horizon is 1 day and both HS and FHS are reported.</li>
        <li>Missing days differ by calendar (Sweden, US, TARGET): changes are taken on a union business-day grid, and a market closed on a day carries its move to its next open day.</li>
      </ul></div>
    <figure class="fig"><figcaption><span>EUR ESTR par quotes: 1% and 99% of 250 one-day scenario changes, bp</span>{tag("scenario")}</figcaption>{F['envelope']}</figure>
  </article>
  <div class="opts" role="region" aria-labelledby="o-fac" tabindex="0"><table><caption id="o-fac">Risk factors and shock types</caption>
  <thead><tr><th scope="col">Factor</th><th scope="col">Coordinate</th><th scope="col">Shock type</th><th scope="col">Note</th></tr></thead><tbody>{rows}</tbody></table></div>
</section>
<section id="refs">
  <h2>References</h2>
  <ol class="refs">""")
    for i, (txt, url) in enumerate(REFS, 1):
        link = f' <a href="{url}">Link</a>' if url else ""
        h.append(f'<li id="r{i}">{html.escape(txt)}{link}</li>')
    h.append(f"""</ol>
</section>
<footer><p>Generated by <code>scripts/build_curves_surfaces.py</code> from <code>data/canonical</code>. Companion page: <a href="how_it_works.html">how the synthetic market works</a>. Open choices: <code>docs/decisions.md</code>.</p></footer>
</main>
</body>
</html>""")
    return "\n".join(h)


def main():
    F, S = figures()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page(F, S), encoding="utf-8")
    p = S["fit"]
    print(f"wrote {OUT}: {OUT.stat().st_size / 1e3:.0f} kB | ois err {S['ois_err']:.1e} bp, proj err {S['proj_err']:.1e} bp, "
          f"essvi rmse {p['rmse_bp']:.1f} bp, but {p['but1']:.2f}/{p['but2']:.2f}, cal {p['calendar_ok']}, gmin {p['g_min']:.3f}, "
          f"rho {np.round(p['rho'], 2)}, truth {S['truth']}, eta {p['eta']:.2f} gamma {p['gamma']:.2f}, pca3 {S['pca3']:.1f}, vpca3 {S['vol_pca3']:.0f}")


if __name__ == "__main__":
    main()
