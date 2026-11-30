"""Build reports/how_it_works.html: a one-page explainer of the synthetic market and the market data monitor.

    uv run python scripts/build_writeup.py

Figures are small inline SVGs drawn from the generated data. Each one is tagged with the layer it reads:
truth (generator state, validation only), raw (what the mock vendors delivered) or canonical (cleaned).
Formulas are TeX, rendered in the browser by KaTeX.
"""
from __future__ import annotations

import html
from pathlib import Path

import numpy as np
import pandas as pd

from randr.canonical import market
from randr.marketdata import raw as rw

ROOT = Path("data")
TRUTH, RAW, CANON = ROOT / "_generator_truth", ROOT / "raw", ROOT / "canonical"
OUT = Path("reports/how_it_works.html")
MINUS = "−"


# ------------------------------------------------------------------ tiny SVG charts
def _nice(lo, hi, n=3):
    span = hi - lo or abs(hi) or 1.0
    raw = span / n
    mag = 10 ** np.floor(np.log10(raw))
    step = min((s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw), default=10 * mag)
    a = np.floor(lo / step) * step
    return [a + i * step for i in range(int(np.ceil((hi - a) / step - 1e-9)) + 1)]


def _fmt(v, unit=""):
    if abs(v) >= 1000:
        s = f"{v:,.0f}"
    elif abs(v) >= 100 or float(v).is_integer():
        s = f"{v:.0f}"
    elif abs(v) >= 10:
        s = f"{v:.1f}".rstrip("0").rstrip(".")
    else:
        s = f"{v:.2f}".rstrip("0").rstrip(".")
    return s.replace("-", MINUS) + unit


def _days(x):
    return pd.to_datetime(np.asarray(x)).values.astype("datetime64[D]").astype(float)


def svg_lines(series, *, w=400, h=200, unit="", xkind="date", xticks=None, zero=False, label="", logx=False, dots=False):
    """series: list of dict(name, x, y, slot, dash?). Lines are labelled directly at their right end."""
    L, R, T, B = 44, 96, 10, 22
    for s in series:
        x = _days(s["x"]) if xkind == "date" else np.asarray(s["x"], float)
        s["_x"] = np.log(x) if logx else x
    allx = np.concatenate([s["_x"] for s in series])
    ally = np.concatenate([np.asarray(s["y"], float) for s in series])
    ally = ally[np.isfinite(ally)]
    x0, x1 = allx.min(), allx.max()
    lo, hi = ally.min(), ally.max()
    if zero:
        lo, hi = min(lo, 0), max(hi, 0)
    ticks = _nice(lo, hi)
    lo, hi = min(lo, ticks[0]), max(hi, ticks[-1])
    px = lambda x: L + (x - x0) / (x1 - x0 or 1) * (w - L - R)
    py = lambda y: T + (hi - y) / (hi - lo or 1) * (h - T - B)
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{html.escape(label)}">']
    for t in ticks:
        out.append(f'<line class="grid" x1="{L}" x2="{w - R}" y1="{py(t):.1f}" y2="{py(t):.1f}"/>'
                   f'<text class="tick" x="{L - 6}" y="{py(t) + 3.5:.1f}" text-anchor="end">{_fmt(t, unit)}</text>')
    if zero and lo < 0 < hi:
        out.append(f'<line class="zero" x1="{L}" x2="{w - R}" y1="{py(0):.1f}" y2="{py(0):.1f}"/>')
    if xkind == "date":
        d0, d1 = pd.Timestamp(int(x0), unit="D"), pd.Timestamp(int(x1), unit="D")
        if (d1 - d0).days > 500:
            marks = [(pd.Timestamp(f"{y}-01-01"), str(y)) for y in range(d0.year + 1, d1.year + 1)]
        else:
            marks = [(m, f"{m:%b %y}") for m in pd.date_range(d0, d1, freq="MS")]
        for m, lab in marks:
            out.append(f'<text class="tick" x="{px(_days([m])[0]):.1f}" y="{h - 6}" text-anchor="middle">{lab}</text>')
    else:
        for xv, lab in (xticks or []):
            out.append(f'<text class="tick" x="{px(np.log(xv) if logx else xv):.1f}" y="{h - 6}" text-anchor="middle">{lab}</text>')
    ends = []
    for s in series:
        x, y = s["_x"], np.asarray(s["y"], float)
        ok = np.isfinite(y)
        x, y = x[ok], y[ok]
        if len(x) > 600:
            idx = np.unique(np.linspace(0, len(x) - 1, 600).astype(int))
            x, y = x[idx], y[idx]
        pts = " ".join(f"{px(a):.1f},{py(b):.1f}" for a, b in zip(x, y))
        dash = ' stroke-dasharray="4 3"' if s.get("dash") else ""
        out.append(f'<polyline class="ln s{s["slot"]}"{dash} points="{pts}"/>')
        if dots:
            out += [f'<circle class="dot s{s["slot"]}" cx="{px(a):.1f}" cy="{py(b):.1f}" r="3"/>' for a, b in zip(x, y)]
        ends.append([py(y[-1]), s["name"]])
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 13)
    for yy, name in ends:
        out.append(f'<text class="lab" x="{w - R + 8}" y="{yy + 4:.1f}">{html.escape(name)}</text>')
    out.append("</svg>")
    return "".join(out)


def svg_bars(y, *, w=400, h=200, slot=0, label="", xtext=None):
    L, R, T, B = 44, 12, 10, 22
    ticks = _nice(0, max(y))
    hi = max(max(y), ticks[-1])
    bw = (w - L - R) / len(y)
    py = lambda v: T + (hi - v) / hi * (h - T - B)
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{html.escape(label)}">']
    for t in ticks:
        out.append(f'<line class="grid" x1="{L}" x2="{w - R}" y1="{py(t):.1f}" y2="{py(t):.1f}"/>'
                   f'<text class="tick" x="{L - 6}" y="{py(t) + 3.5:.1f}" text-anchor="end">{_fmt(t)}</text>')
    for i, v in enumerate(y):
        x = L + i * bw
        out.append(f'<rect class="bar s{slot}" x="{x + 0.5:.1f}" y="{py(v):.1f}" width="{max(bw - 1.5, 0.8):.1f}" height="{py(0) - py(v):.1f}" rx="1"><title>{v:.1f}</title></rect>')
        if xtext and xtext[i]:
            out.append(f'<text class="tick" x="{x:.1f}" y="{h - 6}">{xtext[i]}</text>')
    out.append("</svg>")
    return "".join(out)


def svg_hbars(labels, values, *, w=400, slot=0, label=""):
    L, R, row = 150, 44, 22
    h = row * len(labels) + 4
    hi = max(values)
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{html.escape(label)}">']
    for i, (lab, v) in enumerate(zip(labels, values)):
        y = 2 + i * row
        bw = (w - L - R) * v / hi
        out.append(f'<text class="tick" x="{L - 8}" y="{y + 14}" text-anchor="end">{html.escape(lab)}</text>'
                   f'<rect class="bar s{slot}" x="{L}" y="{y + 4}" width="{max(bw, 1.5):.1f}" height="{row - 9}" rx="2"/>'
                   f'<text class="tick" x="{L + bw + 6:.1f}" y="{y + 14}">{v:,}</text>')
    out.append("</svg>")
    return "".join(out)


# ------------------------------------------------------------------ data
_cache: dict = {}


def raw_series(src, ds, ticker, field=None, tenor=None, strike=None):
    if (src, ds) not in _cache:
        _cache[(src, ds)] = rw.latest(rw.load(RAW, src, ds))
    d = _cache[(src, ds)]
    m = d.ticker == ticker
    if field is not None:
        m &= d.field == field
    if tenor is not None:
        m &= d.tenor == tenor
    if strike is not None:
        m &= d.strike == strike
    return d[m].set_index("value_date").value.sort_index()


def clean(s):
    """Same display filter as the monitor: drop spike-and-revert prints."""
    df = pd.DataFrame(dict(value_date=s.index, ticker="x", field="x", tenor="", strike=-1.0, value=s.values))
    return s.drop(rw.outliers(df).value_date.values, errors="ignore")


def figures():
    F = {}
    eq = pd.read_parquet(TRUTH / "equity.parquet")
    idx = ["SX5E", "SPX", "OMXS30"]
    F["equity"] = svg_lines([dict(name=k, slot=i, x=g.date, y=100 * g.spot / g.spot.iloc[0])
                             for i, k in enumerate(idx) for g in [eq[eq["index"] == k]]], label="Index levels rebased to 100")
    sx = eq[eq["index"] == "SX5E"].set_index("date")
    F["variance"] = svg_lines([dict(name=k, slot=i, x=g.date, y=100 * np.sqrt(g["var"]).rolling(5, min_periods=1).mean())
                               for i, k in enumerate(idx) for g in [eq[eq["index"] == k]]],
                              unit="%", label="Instantaneous vol by index")
    vs = _cache.setdefault(("volfeed", "equity_vol_surface"), rw.latest(rw.load(RAW, "volfeed", "equity_vol_surface")))
    vs = vs[(vs.ticker == "SX5E") & (vs.value_date == vs.value_date.max())]
    F["ssvi"] = svg_lines([dict(name=t, slot=i, x=g.strike, y=g.value) for i, t in enumerate(["1M", "3M", "1Y", "2Y"])
                           for g in [vs[vs.tenor == t].sort_values("strike")]],
                          unit="%", xkind="num", dots=True, label="SX5E smiles by expiry",
                          xticks=[(60, "60%"), (80, "80%"), (100, "100%"), (120, "120%"), (140, "140%")])
    rt = pd.read_parquet(TRUTH / "rates.parquet")
    sek = rt[rt.ccy == "SEK"].set_index("date")
    F["policy"] = svg_lines([dict(name="Policy", slot=0, x=sek.index, y=100 * sek.policy),
                             dict(name="SWESTR", slot=1, x=sek.index, y=100 * sek.on_rate),
                             dict(name="Neutral", slot=2, x=sek.index, y=100 * sek.neutral, dash=True)],
                            unit="%", zero=True, label="SEK policy, overnight and neutral rate")
    ois = _cache.setdefault(("rateslink", "ois_swaps"), rw.latest(rw.load(RAW, "rateslink", "ois_swaps")))
    last = ois.value_date.max()
    yrs = lambda t: float(t[:-1]) / (52 if t[-1] == "W" else 12 if t[-1] == "M" else 1)
    cur = []
    for i, (c, pre) in enumerate((("SEK", "SEK_SWESTR_OIS_"), ("EUR", "EUR_ESTR_OIS_"), ("USD", "USD_SOFR_OIS_"))):
        g = ois[(ois.value_date == last) & ois.ticker.str.startswith(pre)]
        g = g.assign(T=g.ticker.str.replace(pre, "").map(yrs)).sort_values("T")
        cur.append(dict(name=c, slot=i, x=g["T"], y=g.value))
    F["curves"] = svg_lines(cur, unit="%", xkind="num", logx=True, dots=True, label="OIS par curves",
                            xticks=[(1 / 12, "1M"), (1, "1Y"), (2, "2Y"), (5, "5Y"), (10, "10Y"), (30, "30Y")])
    fx = pd.read_parquet(TRUTH / "fx.parquet").set_index("date")
    F["fx"] = svg_lines([dict(name="EURSEK", slot=0, x=fx.index, y=fx.EURSEK)], label="EURSEK")
    bd = pd.read_parquet(TRUTH / "bonds.parquet")
    F["bonds"] = svg_lines([dict(name=b, slot=i, x=g.date, y=g.clean) for i, b in enumerate(["DBR 0 08/26", "SGB 1059", "SGB 1061", "SGB 1063"])
                            for g in [bd[bd.bond == b]]], label="Clean prices pulling to par")
    dv = sx.div_points
    mth = dv.groupby(dv.index.to_period("M")).sum()
    mth = mth[mth.index >= pd.Period("2022-01", "M")]
    F["divs"] = svg_bars(mth.values.tolist(), xtext=[str(p.year) if p.month == 1 else "" for p in mth.index], label="SX5E dividends by month")
    o = market.load(CANON, "option_eod", "2025-12-01", "2026-03-31")
    o = o[o.instrument_id == "OPT.OESX.20260320.C.2200"].set_index("date").sort_index()
    ix = market.load(CANON, "index_eod", "2025-12-01", "2026-03-31")
    ix = ix[ix.instrument_id == "INDEX.SX5E"].set_index("date").close.reindex(o.index)
    F["listed"] = svg_lines([dict(name="Settlement", slot=0, x=o.index, y=o.settle_price),
                             dict(name="Intrinsic", slot=1, x=o.index, y=(ix - 2200).clip(lower=0), dash=True)],
                            label="OESX MAR26 2200 call ageing to expiry")
    q = pd.read_parquet(TRUTH / "quirk_log.parquet")
    k = q.kind.str.replace(r"^outlier_.*", "outlier", regex=True).str.replace("_", " ").str.capitalize().value_counts()
    F["quirks"] = svg_hbars(k.index.tolist(), k.values.tolist(), label="Injected quirks by kind")
    # monitor thumbnails: raw, cleaned for display like the monitor
    closes = {k: clean(raw_series(s, "index_close", k)) for k, s in (("SX5E", "stoxx"), ("SPX", "spdji"), ("OMXS30", "nasdaqnordic"))}
    F["m_dd"] = svg_lines([dict(name=k, slot=i, x=s.index, y=100 * (s / s.cummax() - 1)) for i, (k, s) in enumerate(closes.items())],
                          unit="%", zero=True, label="Drawdown from running peak")
    pre = {"SEK": "SEK_SWESTR_OIS_", "EUR": "EUR_ESTR_OIS_", "USD": "USD_SOFR_OIS_"}
    F["m_slope"] = svg_lines([dict(name=c, slot=i, x=a.index, y=100 * (b - a).dropna())
                              for i, c in enumerate(pre) for a, b in [(clean(raw_series("rateslink", "ois_swaps", pre[c] + "2Y")),
                                                                     clean(raw_series("rateslink", "ois_swaps", pre[c] + "10Y")))]
                              for _ in [0]], zero=True, label="2s10s slope in bp")
    m = {p: clean(raw_series("fxfeed", "spot_snapshot", p, "mid")) for p in ("EURSEK", "EURUSD", "USDSEK")}
    tri = ((m["USDSEK"] - m["EURSEK"] / m["EURUSD"]) * 1e4).dropna()
    F["m_tri"] = svg_lines([dict(name="USDSEK", slot=0, x=tri.index, y=tri)], zero=True, label="Triangulation residual in pips")
    sk = (clean(raw_series("volfeed", "equity_vol_surface", "SX5E", tenor="3M", strike=90.0))
          - clean(raw_series("volfeed", "equity_vol_surface", "SX5E", tenor="3M", strike=110.0))).dropna()
    F["m_skew"] = svg_lines([dict(name="SX5E", slot=0, x=sk.index, y=sk)], label="SX5E 3M skew")
    return F


# ------------------------------------------------------------------ content
def T(s):  # TeX, escaped for HTML; KaTeX reads the decoded text
    return html.escape(s, quote=False)


WORLD = [
    dict(id="equity", title="Equity indices", fig="equity", layer="truth", fig_cap="Spot, rebased to 100",
         tex=[r"\ln\frac{S_{t+\Delta}}{S_t} = \Big(\mu - \tfrac12 v_t - \lambda_t \bar k\Big)\Delta + \sqrt{v_t\Delta}\;Z_t + J_t,\qquad \mu = \text{ERP} + 2\%",
              r"S_{t+\Delta} \;\leftarrow\; S_{t+\Delta} - D_{t+\Delta}",
              r"\lambda_t = \lambda_0 \min\!\Big(\tfrac1N\textstyle\sum_i v^i_t/\bar v^i,\,4\Big)^{1.5},\qquad J^i_t = a_i u^i_t \sum_{j=1}^{N_t} Y_j,\quad N_t \sim \operatorname{Poisson}(\lambda_t\Delta),\ Y_j \sim \mathcal N(m_J, s_J^2)",
              r"Z^i_t = \rho_{sv}\,\zeta^i_t + \sqrt{1-\rho_{sv}^2}\;\epsilon^i_t,\qquad \operatorname{corr}(\epsilon^i, \epsilon^j) = c_{\text{calm}} + (c_{\text{stress}} - c_{\text{calm}})\, s_t"],
         notes=[r"\(v_t\) is the index's instantaneous variance: annualised, so \(\sqrt{v_t}\) is today's spot vol (\(v_t = 0.04\) means 20% vol). It moves every day and is simulated in the next block, Variance and stress.",
                r"Jumps are common to all indices: one arrival draw and one size, scaled per index by \(a_i \in [0.7, 1.3]\) and \(u^i_t \in [0.85, 1.15]\). \(\lambda_0 \approx 1.9\) a year at median variance \(\bar v\), at most \(8\lambda_0\).",
                r"Each jump also kicks the fast variance factor up, and higher variance raises \(\lambda_t\), so crashes cluster. \(\bar k = e^{m_J + s_J^2/2} - 1\) compensates the drift (exactly only for \(a_i u^i_t = 1\)).",
                r"\(\zeta^i\) is the index's own variance shock (next block). Spot correlation between indices is \(\rho_{sv}^2\,c_v + (1-\rho_{sv}^2)\operatorname{corr}(\epsilon^i,\epsilon^j)\), about 0.72 calm and 0.83 in full stress.",
                r"\(D_t\) is the day's dividend at the continuous yield \(q\) (dividend block below), so \(S\) falls by the fraction \(1-e^{-q\Delta}\) every day."],
         steps=[
            ("What one day is made of", r"""The log-return has three parts: a drift, a Gaussian shock scaled by the current variance \(v_t\), and a jump term that is zero on most days. \(v_t\) is the annualised instantaneous variance (the square of today's spot vol), so \(\sqrt{v_t\Delta}\) is the size of a typical one-day move: at 20% vol, \(0.2\sqrt{1/252} \approx 1.3\%\). How \(v_t\) itself moves is the next block. The drift is \(\mu = \text{ERP} + 2\%\): an equity risk premium drawn per index (SX5E 6.0%, SPX 6.4%, OMXS30 3.2%) on top of a 2% risk-free level. Dividends are taken out afterwards at the continuous yield \(q\), so \(\mu\) is a total-return drift and the price index itself grows at \(\mu - q\)."""),
            ("Why −½v", r"""\(e^x\) is convex, so a shock with zero mean in log terms has a positive mean in price terms: \(\mathbb E[e^{\sqrt{v\Delta}Z}] = e^{v\Delta/2}\). Subtracting \(\tfrac12 v_t\) cancels it, so the diffusion adds risk but no expected return. This is the Itô correction, the same \(-\tfrac12\sigma^2\) as in Black-Scholes."""),
            ("Why −λk̄: the jump compensator", r"""Jumps have the same problem, made worse by being one-sided. One jump multiplies the price by \(e^{Y}\), and \(\mathbb E[e^{Y}] = e^{m_J + s_J^2/2} = 1 + \bar k\), so \(\bar k\) is the expected percentage move per jump. For a compound Poisson sum with rate \(\lambda\), \(\mathbb E[e^{J}] = \exp\big(\lambda\Delta(e^{m_J+s_J^2/2}-1)\big) = e^{\lambda \bar k \Delta}\). Subtracting \(\lambda_t \bar k\) from the drift cancels this factor exactly, so the jumps add fat tails and crashes but leave \(\mathbb E[S_{t+\Delta}/S_t] = e^{\mu\Delta}\). In numbers: \(m_J = -3.5\%\) and \(s_J = 2.2\%\) give \(\bar k \approx -3.4\%\) per jump, and with \(\lambda_0 \approx 1.9\) a year \(\lambda_0\bar k \approx -6.5\%\) a year. Without the compensator, most of a 6% risk premium would be eaten by crashes and \(\mu\) would no longer mean what it says. Because \(\bar k \lt 0\), \(-\lambda\bar k\) is positive: between crashes the index drifts up a little faster, and that pays for the crashes it will eventually suffer."""),
            ("Where the compensator comes from", r"""Merton's 1976 jump-diffusion. A Poisson count \(N_t\) is not a martingale (it only goes up), but \(N_t - \lambda t\) is; the subtracted \(\lambda t\) is called the compensator. Applied to price jumps, the compensated process \(\sum (e^{Y_j}-1) - \lambda \bar k t\) has mean zero. In risk-neutral pricing the same term is what keeps the discounted price a martingale."""),
            ("Self-exciting crashes", r"""\(\lambda_t\) is not constant. It scales with the average variance ratio to the power 1.5, capped at 4 (so at most \(4^{1.5} = 8\) times the base rate). Each jump also adds \(\kappa_J|J|\) to the log of variance through the fast factor (\(\kappa_J \approx 7.4\), so a −3.5% jump lifts variance by about 30%). Higher variance raises \(\lambda_t\), which makes the next jump more likely. This is a simple Hawkes-style loop that makes crashes come in clusters, as in 2008 or March 2020. The compensator follows \(\lambda_t\): at the cap it adds about +50% a year to the drift between jumps, matched by a much higher crash rate."""),
            ("Why it is exact only on average", r"""Every index sees the same jump sizes \(Y_j\), scaled by \(a_i u^i_t\) so that some markets fall harder than others. For a scaled jump \(\mathbb E[e^{aY}] = e^{a m_J + a^2 s_J^2/2} \ne 1 + \bar k\) unless \(a = 1\). An index with \(a_i = 1.3\) is therefore slightly under-compensated (it gets a small negative leftover drift), and one with \(a_i = 0.7\) is slightly over-compensated. The error is about \(\lambda (a-1)\bar k\), a fraction of a percent a year."""),
            ("Correlated shocks", r"""\(Z^i\) is built from two pieces: the index's own variance shock \(\zeta^i\) (weight \(\rho_{sv} \approx -0.72\), which gives the leverage effect) and an independent spot shock \(\epsilon^i\). The \(\epsilon\) are correlated across indices with \(c(s_t)\), which rises from 0.60 calm to 0.83 in stress. The variance shocks are also correlated across indices, through a common share \(c_v \approx 0.83\). The total spot correlation is therefore \(\rho_{sv}^2 c_v + (1-\rho_{sv}^2)c(s_t) \approx 0.72 \to 0.83\). Correlations rising in sell-offs is a well-documented feature of equity markets and the reason diversification fails when it is needed most."""),
         ],
         emits=["stoxx/index_close", "spdji/index_close", "nasdaqnordic/index_close"]),
    dict(id="variance", title="Variance and stress", fig="variance", layer="truth", fig_cap="Spot vol \\(\\sqrt{v_t}\\), 5-day average",
         tex=[r"v_t = \xi_0 \exp\!\Big(\nu\alpha\big[(1-\theta)X^1_t + \theta X^2_t\big] - \tfrac12\nu^2\alpha^2 h\Big),\qquad \xi_0 = \bar v\, e^{\frac12\nu^2\alpha^2 h}",
              r"dX^i_t = -k_i X^i_t\,dt + dW^i_t,\qquad \operatorname{corr}(dW^1, dW^2) = \rho_{12},\quad \operatorname{corr}(\zeta, dZ) = \rho_{sv},\ \ \zeta = \alpha\big[(1-\theta)dW^1 + \theta dW^2\big]",
              r"\xi_t(\tau) = \xi_0 \exp\!\Big(\nu\alpha\big[(1-\theta)e^{-k_1\tau}X^1_t + \theta e^{-k_2\tau}X^2_t\big] - \tfrac12\nu^2\alpha^2 h(\tau)\Big)",
              r"s_t = \operatorname{clip}\!\Big(\ln\big(\tfrac1N\textstyle\sum_i v^i_t/\bar v^i\big)\big/\ln 2.5,\;0,\;1\Big)"],
         notes=[r"Two-factor Bergomi: a fast factor (\(k_1 \approx 9.5\)) and a slow one (\(k_2 \approx 0.4\)). \(\rho_{sv} \approx -0.72\) gives the leverage effect. \(h\) is the stationary variance of the factor mix, so \(\mathbb E[v] = \xi_0\) and the median of \(v\) is \(\bar v\) (before jump kicks).",
                r"\(\xi_t(\tau)\) is the forward variance curve; it feeds the vol surface. Variance shocks share about 83% of their noise across indices.",
                r"\(s_t\) is shared by every asset class: it widens spreads, steepens skew and raises correlations."],
         steps=[
            ("Why variance moves", r"""Constant volatility is the biggest thing Black-Scholes gets wrong. Real vol clusters (calm months, then violent weeks), spikes when markets fall and reverts slowly. Modelling \(v_t\) as the exponential of Gaussian factors keeps it positive and makes its distribution right-skewed: big spikes up, no negative vol."""),
            ("Two speeds", r"""The factors are OU processes: they are pulled back to zero at rate \(k_i\). Half-lives are \(\ln 2/k\): the fast factor (\(k_1 \approx 9.5\)) halves in about 18 trading days and the slow one (\(k_2 \approx 0.4\)) in about 1.7 years. A shock spikes vol quickly through the fast factor and leaves a slower residue through the slow one. That is what gives realistic vol term structures (steep at the short end, flat further out) and the long memory of real volatility. \(\theta \approx 0.28\) is the weight of the slow factor; \(\alpha\) rescales the mix so that \((1-\theta)X^1 + \theta X^2\) has the same variance as one OU factor; \(\nu\) is the vol of vol."""),
            ("Why −½ν²α²h", r"""If \(Y \sim \mathcal N(0, h)\), then \(\mathbb E[e^{cY}] = e^{c^2 h/2}\). Subtracting \(\tfrac12\nu^2\alpha^2 h\) makes \(\mathbb E[v] = \xi_0\), so \(\xi_0\) is the long-run mean variance. The code sets \(\xi_0 = \bar v\,e^{\frac12\nu^2\alpha^2 h}\) from the drawn median vol, so \(\bar v\) (for example 16.3% squared for SX5E) is the median of \(v\) and \(\xi_0\) is a bit above it. The jump kicks add extra upward pushes, so the realised mean sits slightly above \(\xi_0\)."""),
            ("The forward variance curve", r"""Given today's factors, \(X^i_{t+\tau}\) is Gaussian with mean \(e^{-k_i\tau}X^i_t\), and only part of its variance is still unknown. Taking the lognormal expectation gives \(\mathbb E_t[v_{t+\tau}] = \xi_t(\tau)\) in closed form, where \(h(\tau)\) is the variance of the part already known today. At \(\tau = 0\) it equals \(v_t\); as \(\tau \to \infty\) it decays to \(\xi_0\). This is Bergomi's insight: model the whole curve of expected future variance, because that is what option prices see. The vol surface below integrates this curve."""),
            ("The leverage effect", r"""The spot shock is correlated with the combined variance shock \(\zeta\) at \(\rho_{sv} \approx -0.72\). When the index falls, variance tends to rise. This is the leverage effect: falling equity makes firms more levered and riskier, and fear makes buyers of protection pay up. It is why equity smiles slope down (puts are expensive) and why drawdowns and vol spikes arrive together in the charts."""),
            ("The stress factor", r"""\(s_t\) compresses the state of the world into one number. It takes the average ratio of each index's variance to its median and maps it on a log scale: \(s = 0\) at or below median variance, \(s = 1\) when variance is 2.5 times its median (vol about 1.58 times its median, for example 16% to 25%). The log makes it respond to proportional moves, and the clip stops calm markets from becoming 'negative stress'. Every other module reads \(s_t\): equity correlations, crash intensity, skew, neutral rates (smoothed), swap spreads, IBOR basis, FX vol and bid/ask spreads. That single link is what makes a crisis show up everywhere at once."""),
         ],
         emits=["none (latent)"]),
    dict(id="ssvi", title="Implied vol surfaces", fig="ssvi", layer="raw", fig_cap="SX5E smiles on the last day, by expiry; x is strike in % of spot",
         tex=[r"\theta_t(T) = \beta \int_0^T \xi_t(u)\,du",
              r"w_t(k,T) = \theta_t(T)\; s_{d(t)}\!\big(k/\sqrt{\theta_t(T)};\,T\big),\qquad s_d(y;T_e) = w^{\text{SPX}}_{d,e}\big(y\sqrt{\theta^{\text{SPX}}_{d,e}}\big)\big/\theta^{\text{SPX}}_{d,e}",
              r"\sigma^{\text{quote}}(K,T) = \sqrt{w(k,T)/T}\;(1+\varepsilon),\qquad k = \ln\frac{K}{S} - (r-q)T"],
         notes=[r"ATM total variance \(\theta\) is the Bergomi forward variance integrated to \(T\), scaled by a variance risk premium \(\beta \approx 1.05\). The smile shape \(s\) is a real SPX smile (raw option quotes, no fitted model), laid out in ATM standard deviations \(y = k/\sqrt\theta\).",
                r"Simulated day \(t\) uses real day \(d(t)\): the 1,305 business days map in order onto 1,305 SPX days, end-aligned (29 Nov 2021 → 26 Sep 2018, 27 Nov 2026 → 29 Dec 2023). All three indices use the same SPX shape. \(r\) is the OIS zero rate, \(q\) the dividend yield.",
                r"\(\varepsilon \sim \mathcal N(0, 0.4\%)\) is contributor noise. 9 expiries \(\times\) 16 strikes per index."],
         steps=[
            ("What the vendor quotes", r"""A grid of Black-Scholes implied vols by expiry and strike (in % of spot), at constant maturity: the '1M 100%' point is a different option every day. The model works in total implied variance \(w = \sigma^2 T\), because the no-arbitrage conditions are simple in \(w\): it must not decrease with \(T\) at a fixed forward-moneyness, and each smile must be convex enough (no negative butterfly)."""),
            ("The ATM level comes from the variance model", r"""Without skew, at-the-money implied variance is the market's expected average variance to expiry. That is \(\int_0^T \xi_t(u)\,du\): the forward variance curve from the previous block, integrated (numerically, on 400 points). In calm markets \(\xi_t\) slopes up to \(\xi_0\) and the ATM term structure is upward sloping; after a spike it slopes down (inverted), as in real stress."""),
            ("The variance risk premium β", r"""Implied variance trades above expected realised variance, because option sellers are writing crash insurance and want paying for it. \(\beta \approx 1.05\) scales the ATM total variance up by 5%. The monitor's implied-vs-realised chart shows the premium on average, with realised vol spiking above implied in sell-offs."""),
            ("The smile shape: real SPX smiles", r"""A parametric shape (SSVI) is too clean: a fit of the same family recovers it almost exactly, so the fit error and the residual are unrealistically small. Instead the shape is the market's own: end-of-day SPX option quotes, 2018 to 2023 (built by <code>scripts/build_smile_library.py</code> into <code>config/real_smiles/</code>). For each expiry: out-of-the-money mid prices (puts below the forward, calls above), each wing cut at the first zero bid, turned into Black implied vols on the put-call-parity forward. No model is fitted, so the smile keeps its real turn-up on the call side and its day-to-day quote noise. A slice is kept if it has at least 20 quotes on both sides of the money and its ATM variance rises with expiry; per day only the expiries bracketing the 9 vendor tenors are stored."""),
            ("Moving a real smile to another index", r"""The real smile is rescaled to the simulated ATM level by measuring moneyness in ATM standard deviations: \(y = k/\sqrt\theta\). A smile that has a 10-point put skew one standard deviation out keeps it at one standard deviation out, whatever the vol level. So a high-vol day of the simulation gets a wider smile in strike and a low-vol day a narrower one, and every index (whatever its level) gets a realistic shape. The date problem is solved by the end-aligned map: the shape changes day by day as the real market did, including the 2020 crash and the 2022 sell-off, but these are not tied to the simulated stress. Real skew and simulated stress are independent."""),
            ("Reading a slice", r"""Between real expiries the shape is interpolated linearly in \(T\); before the first and after the last it is flat. Inside the quoted strikes it is linear between the quotes (stored every 0.1 ATM standard deviations); outside, it continues linearly with the slope of the outer half standard deviation, in \(w\) clipped to [−2, 0] on the put side and [0, 2] on the call side (Lee's moment bound), so the far wings never explode. Raw quotes are not guaranteed arbitrage-free between neighbouring strikes; the fit downstream is checked for that."""),
            ("Noise", r"""Each quote is multiplied by \(1 + \varepsilon\), \(\varepsilon \sim \mathcal N(0, 0.4\%)\), and rounded to 0.01 vol points. That stands in for disagreement between contributors, so the vendor grid is close to, but never exactly, the generator's surface."""),
         ],
         emits=["volfeed/equity_vol_surface"]),
    dict(id="policy", title="Policy and overnight rates", fig="policy", layer="truth", fig_cap="SEK: policy rate, SWESTR and the latent neutral rate, %",
         tex=[r"r^{n}_t = \bar r + M_t - c\,\bar s_t,\qquad \bar s_t = \operatorname{EWMA}(s_t),\ \text{half-life 40 days}",
              r"g = r^{n}_{t_a} - r^{p},\qquad P(\text{move at a meeting}) = \Big(1 + e^{-(|g| - h)/8\,\text{bp}}\Big)^{-1},\qquad \text{no move if } |g| \lt 12.5\,\text{bp}",
              r"r^{ON}_t = r^{p}_t + \delta + u_t,\qquad u_t = 0.6\,u_{t-1} + 0.8\,\text{bp}\cdot\epsilon_t"],
         notes=[r"Central banks move only on meeting dates, by 25, 50 or 75 bp depending on \(|g|\), effective a few days after the announcement \(t_a\). The hurdle \(h\) is 30 bp, or 75 bp to reverse the last move.",
                r"\(M_t\) is a macro factor (OU, correlated across currencies). Persistent stress lowers the neutral rate. SEK and EUR can go negative; the USD rate has a floor at 0.125% (a 0–0.25% target range).",
                r"SOFR also gets month-end and quarter-end spikes."],
         steps=[
            ("Step 1: the neutral rate, where the bank wants to be", r"""\(r^n_t\) is latent; nobody publishes it. It has three parts. \(\bar r\) is the long-run neutral rate, drawn once (SEK and EUR about 2.1%, USD 2.5%). \(M_t\) is a macro factor, an OU process with mean reversion \(\kappa \approx 0.44\) a year (half-life about 1.6 years) and vol about 1.4% a year, that stands in for inflation and the business cycle. It is correlated across SEK, EUR and USD (about 0.67) because cycles are global. \(-c\,\bar s_t\) is the stress cut: in a crisis central banks ease, by up to \(c \approx 2.1\%\) at full stress. They react to persistent stress, not one bad day, so \(\bar s\) is an exponentially weighted average of \(s_t\) with a 40-day half-life."""),
            ("Step 2: meetings and the gap", r"""Banks do not track their target continuously. They meet about eight times a year on a fixed pattern (Riksbank: fourth Wednesday of eight months; ECB: third Thursday; Fed: last Wednesday). On each announcement day the gap \(g\) between neutral and the current policy rate measures how far off target the bank is."""),
            ("Step 3: whether to move", r"""The probability of moving is a logistic function of \(|g|\) centred on a hurdle \(h\) with a width of 8 bp. With \(|g| = h\) it is a coin flip; 25 bp above the hurdle it is about 96%, 25 bp below about 4%. Below 12.5 bp the bank never moves. The hurdle is 30 bp normally and 75 bp to reverse: if the last non-zero move among the previous three meetings went the other way, a U-turn needs a much bigger gap. That is policy inertia. Banks hate flip-flopping, which is why real rate paths show runs of hikes, a plateau, then runs of cuts."""),
            ("Step 4: how far to move", r"""25 bp normally, 50 bp if \(|g| \gt 1\%\), 75 bp if \(|g| \gt 2\%\) (the 2022 jumbo hikes). The change takes effect after the bank's own lag: Riksbank 7 days, ECB 6, Fed 1. The policy rate is therefore a staircase that trails the smooth neutral line in the chart."""),
            ("Step 5: what each bank publishes", r"""The Riksbank publishes one policy rate. The ECB rate in the model is the deposit facility rate; MRO is DFR + 50 bp (+15 bp from 18 Sep 2024, as in reality) and MLF is MRO + 25 bp. The Fed rate in the model is the middle of the target range; the published lower bound is the mid minus 12.5 bp and the upper bound is lower + 25 bp."""),
            ("Step 6: the floor for USD", r"""The model lets neutral rates go below zero, and the Riksbank and ECB really did set negative rates (both down to −0.50%), so SEK and EUR policy has no floor. The Fed never has: at the zero lower bound (2008–15 and 2020–22) it held the target range at 0–0.25%. So a USD cut can never take the mid below 0.125%; a bank that wants to go lower just stays there until neutral rises again. Without the floor the published range (whose lower bound cannot be negative) would read 0–0.25% while SOFR and the USD curve printed below zero, and the data would contradict itself. On the current path the floor never binds: USD starts at 0.125% and doesn't go lower."""),
            ("Step 7: the overnight rate", r"""SWESTR, €STR and SOFR are averages of real overnight trades, so they don't print exactly at the policy rate. \(\delta\) is a fixed spread (SEK about −10 bp, EUR −9 bp, USD about 0). \(u_t\) is AR(1) noise with persistence 0.6 and 0.8 bp shocks (stationary sd about 1 bp) for day-to-day liquidity. SOFR also gets month-end (about 6 bp) and quarter-end (about 18 bp) spikes, scaled by a random 0.5 to 1.5: banks shrink balance sheets for reporting dates, so repo gets expensive. Overnight fixings are published the next business day."""),
         ],
         emits=["riksbank/policy_rate", "riksbank/swestr", "ecb/policy_rates", "ecb/estr", "nyfed/fed_funds_target", "nyfed/sofr"]),
    dict(id="curves", title="Yield curves", fig="curves", layer="raw", fig_cap="OIS par curves on the last day, log maturity axis",
         tex=[r"z(\tau) = \beta_0 + \beta_1 L(\tau) + \beta_2\big(L(\tau) - e^{-\tau/\lambda}\big),\qquad L(\tau) = \frac{1-e^{-\tau/\lambda}}{\tau/\lambda}",
              r"\beta_0 = \bar r + 0.6\,(r^n_t - \bar r) + \text{TP} + \text{OU}_t,\qquad \beta_1 = r^{p}_t + \delta - \beta_0,\qquad \beta_2 = \text{OU}_t",
              r"R^{OIS}(T) = \frac{1 - P(T)}{\sum_i \delta_i P(t_i)},\qquad P(\tau) = e^{-z(\tau)\tau}",
              r"z^{gov}(\tau) = z(\tau) - \text{sp}_t(\tau),\qquad \text{sp}_t = \text{sp}^{0} + \text{OU}_t + 8\,\text{bp}\cdot s_t",
              r"R^{IBOR}(T) = R^{OIS}(T) + \frac{\sum_j \delta_j P(t_j)\, b_t(t_j)}{\sum_i \delta_i P(t_i)},\qquad b_t = \max\!\big(b^{0}\big(1 + (m-1)s_t\big) + \text{OU}_t,\ 1\,\text{bp}\big)"],
         notes=[r"Nelson-Siegel OIS zero curve per currency. The short end is pinned to policy plus the overnight spread; \(\beta_0\) follows 60% of the neutral rate's moves plus a term premium, \(\beta_2\) is OU.",
                r"Government curves sit below OIS by a swap spread (above it for long USD); IBOR swaps sit above OIS by a tenor basis \(b\). Both widen with stress.",
                r"IBOR fixings are the simple OIS rate plus the basis plus a fixed per-tenor add-on."],
         steps=[
            ("Step 1: one curve from three numbers", r"""Nelson and Siegel (1987) describe a whole zero curve with three factors, each with a fixed shape. \(\beta_0\) is the level: its loading is 1 everywhere, so \(z(\infty) = \beta_0\). \(\beta_1\) is the slope: \(L(\tau)\) falls from 1 at \(\tau = 0\) to 0 far out, so \(z(0) = \beta_0 + \beta_1\). \(\beta_2\) is the curvature: its loading is zero at both ends and peaks in the middle, adding a hump or a dip. \(\lambda\) (about 2.5 years; unrelated to the jump intensity) sets where the slope fades out and the hump peaks. Central banks use the same family for their published curves."""),
            ("Step 2: the short end is the overnight rate", r"""\(\beta_1 = r^p_t + \delta - \beta_0\) forces \(z(0) = r^p_t + \delta\). An OIS curve is the market's expectation of the overnight rate, so its very short end must sit on today's overnight rate. The curve uses policy plus the fixed spread, without the daily noise \(u_t\) or the SOFR spikes, so it doesn't jiggle with repo noise."""),
            ("Step 3: the long end", r"""Long rates are where policy is expected to settle, plus compensation for lending long. \(\beta_0\) is the long-run neutral rate plus 60% of the current deviation of neutral from it (a macro shock is expected to fade, so long rates move less than the neutral rate), plus a term premium (0.7 to 0.8%), plus its own OU factor (\(\kappa \approx 0.76\), vol about 0.7% a year) for long-end moves unrelated to policy. When policy sits above \(\beta_0\), as after the 2022–23 hikes, \(z(0) \gt z(\infty)\) and the curve inverts. That is what the 2s10s chart shows."""),
            ("Step 4: from zero rates to par swap rates", r"""Vendors quote par swap rates, not zero rates. An OIS swap is fair when the fixed leg is worth the floating leg. The floating leg is worth \(1 - P(T)\): compounding overnight rates to \(T\) is the same as investing 1 today and getting it back at \(T\). The fixed leg is \(R\) times the annuity \(\sum \delta_i P(t_i)\) (annual payments, a short first period for broken tenors). Equating the two gives \(R\). Tenors under a year are a single period: \(R = (e^{zT}-1)/T\)."""),
            ("Step 5: government curves", r"""Governments do not borrow at OIS. Credit quality, the collateral value of bonds, supply and regulation all move the gap. The model subtracts a swap spread per tenor (linearly interpolated, flat outside 1Y–30Y): a drawn base, plus OU noise (\(\kappa = 2\), vol 4 bp), plus 8 bp at full stress (flight to quality). SEK and EUR governments yield below OIS; long USD Treasuries yield above SOFR swaps (negative swap spreads, a real post-2015 feature). The Riksbank and Treasury publish par yields (annual and semi-annual coupons); the ECB publishes AAA zero rates."""),
            ("Step 6: IBOR swaps and fixings", r"""STIBOR and EURIBOR include bank credit and term liquidity risk that overnight rates don't. The basis \(b\) (about 20–30 bp at 3M, falling to about 6 bp at 30Y) gets OU noise (\(\kappa = 3\), vol 3 bp), is multiplied by up to \(m \approx 1.9\) in stress (as bank spreads blew out in 2008 and 2020) and is floored at 1 bp. An IBOR swap's floating leg pays OIS plus \(b\) every 3M (SEK) or 6M (EUR); the PV of that extra spread, divided by the fixed annuity, is added to the OIS par rate. The fixings themselves are the simple OIS rate to the tenor, plus \(b\), plus a fixed add-on per tenor (STIBOR TN −5 bp up to 6M +6 bp; EURIBOR 1W −8 bp up to 12M +22 bp) to shape the money-market curve."""),
         ],
         emits=["rateslink/ois_swaps", "rateslink/ibor_swaps", "riksbank/govt_yields", "ecb/aaa_yield_curve", "ustreasury/par_yield_curve", "swedbankers/stibor", "emmi/euribor"]),
    dict(id="fx", title="FX", fig="fx", layer="truth", fig_cap="EURSEK",
         tex=[r"X_t = \bar X\, e^{x_t},\qquad x_t = x_{t-1} e^{-0.35\Delta} + \sigma_t\sqrt{\Delta}\, z_t - \beta_J J_t",
              r"\sigma_t = \sigma\,\big(2.5^{s_t}\big)^{\beta_v},\qquad z_t = c\,\bar Z^{eq}_t / \operatorname{sd}(\bar Z^{eq}) + \sqrt{1-c^2}\,\epsilon_t",
              r"X^{USDSEK}_t = X^{EURSEK}_t / X^{EURUSD}_t"],
         notes=[r"EURSEK and EURUSD are simulated as slowly mean-reverting log deviations; USDSEK is the cross. SEK weakens in equity sell-offs (\(c \lt 0\), \(\beta_J \approx 0.33\)); for EURUSD \(\beta_J = -0.25\), so the dollar strengthens on crashes.",
                r"\(2.5^{s_t}\) is the variance ratio implied by the stress factor, so FX vol is never below its base \(\sigma\) and at most \(2.5^{\beta_v}\) times it.",
                r"The vendor adds its own small noise per cross and a bid/ask spread that widens with stress, so the cross does not tie out exactly."],
         steps=[
            ("Step 1: log deviations from a start level", r"""Each simulated pair is \(\bar X e^{x_t}\), where \(\bar X\) is a drawn start level (EURSEK about 10.28, EURUSD 1.11) and \(x_0 = 0\). Working in logs keeps rates positive and treats a 10% fall and a 10% rise the same way, which matters because EURSEK and SEKEUR are the same market seen from two sides."""),
            ("Step 2: weak mean reversion", r"""Each day \(x\) is multiplied by \(e^{-0.35\Delta}\): a half-life of about two years back to \(\bar X\). Short-term FX is close to a random walk, but over years currencies don't wander off forever (purchasing power and trade flows pull them back). It also keeps a five-year path plausible."""),
            ("Step 3: vol rises with stress", r"""Base vols are about 8% (EURSEK) and 7% (EURUSD). They are scaled by \((2.5^{s_t})^{\beta_v}\) with \(\beta_v \approx 0.27\): in full stress FX vol is about 28% higher. FX vol rises in risk-off periods but less than equity vol, hence the small exponent. The scaling uses the stress factor, so it is capped and never drops below base in very calm markets."""),
            ("Step 4: shocks tied to equities", r"""The FX shock mixes the average equity shock (rescaled to unit variance) with independent noise. For EURSEK \(c \approx -0.34\): equities down, EURSEK up, meaning SEK weakens. The krona is a small, open, risk-sensitive currency and behaves this way in real sell-offs. For EURUSD \(c \approx +0.14\)."""),
            ("Step 5: crash moves", r"""On a jump day the pair also moves by \(-\beta_J J\), using the common jump before per-index scaling. With \(J \lt 0\), EURSEK gaps up (SEK weaker, \(\beta_J \approx 0.33\)) and EURUSD gaps down (\(\beta_J = -0.25\), the dollar as a safe haven)."""),
            ("Step 6: the cross and the vendor", r"""Only two pairs are independent; USDSEK = EURSEK / EURUSD or there would be a triangular arbitrage. In truth the cross ties out exactly. The FX vendor then multiplies each pair's mid by independent noise (sd 0.3 bp) and quotes a bid/ask spread (EURSEK 15 pips, EURUSD 0.4 pips, USDSEK 20 pips) that widens by up to 3 times with stress. The quoted triangle therefore doesn't close exactly, and that residual is what the monitor's triangulation chart watches. The ECB reference rate is the same truth with independent noise of about 7 bp, standing in for the time difference between the fix and the vendor snapshot."""),
         ],
         emits=["fxfeed/spot_snapshot", "ecb/fx_reference"]),
    dict(id="bonds", title="Government bonds", fig="bonds", layer="truth", fig_cap="Clean price per 100; each line pulls to par at maturity",
         tex=[r"\text{dirty}_t = \sum_i c\, e^{-(z^{gov}(\tau_i) + \varepsilon_t)\tau_i} + 100\, e^{-(z^{gov}(\tau_n) + \varepsilon_t)\tau_n},\qquad \tau_i = \frac{\text{days to coupon } i}{365}",
              r"\text{AI}_t = c\,\frac{t - t_{\text{prev}}}{t_{\text{next}} - t_{\text{prev}}},\qquad \text{clean}_t = \text{dirty}_t - \text{AI}_t"],
         notes=[r"14 invented SGB and DBR lines, annual coupons. \(\varepsilon_t\) is an OU richness term per bond (\(\kappa = 4\), vol 10 bp), so each bond trades at a small spread to the curve."],
         steps=[
            ("Step 1: a bond is a set of cash flows", r"""Each line pays an annual coupon \(c\) and 100 at maturity. Its full ('dirty') price is the present value of what is left, discounted on the government zero curve from the previous block. Coupon dates are counted back from maturity in whole years; times are actual days over 365."""),
            ("Step 2: each bond is a little rich or cheap", r"""Real bonds don't sit exactly on a fitted curve. Benchmark status, repo specialness, futures delivery and supply all make individual lines rich or cheap. \(\varepsilon_t\) is a per-bond OU spread (mean reversion \(\kappa = 4\), half-life about 2 months, vol 10 bp) added to every discount rate. That is what makes relative value and a curve fit with residuals possible."""),
            ("Step 3: accrued interest and the clean price", r"""Between coupon dates the seller has earned part of the next coupon, so the buyer pays it as accrued interest: a straight-line share of the coupon by days elapsed (actual/actual for annual coupons). Markets quote the clean price, dirty minus accrued, because it does not saw-tooth on coupon dates. The dirty price drops by the coupon when it is paid; the clean price does not."""),
            ("Step 4: pull to par", r"""As maturity approaches, fewer cash flows are left and they are discounted over shorter times, so every price converges to 100 at maturity whatever rates do. That is visible in the chart: the near lines (DBR 0 08/26, SGB 1059) flatten into 100, while the long SGB 1063 swings with rates."""),
            ("Step 5: what the vendor delivers", r"""The bond feed publishes clean price (3 decimals) and accrued (5 decimals) per line, and a reference file with coupon, issue and maturity dates. The monitor solves back for the yield from clean plus accrued."""),
         ],
         emits=["bondfeed/govt_bond_prices", "bondfeed/bond_reference"]),
    dict(id="divs", title="Dividends", fig="divs", layer="truth", fig_cap="SX5E dividend points per month: a continuous yield, so the amount follows the index level",
         tex=[r"D_{t+\Delta} = \tilde S_{t+\Delta}\big(1 - e^{-q\Delta}\big),\qquad \tilde S_{t+\Delta} = S_t\, e^{\text{return}},\qquad S_{t+\Delta} = \tilde S_{t+\Delta} - D_{t+\Delta} = \tilde S_{t+\Delta}\, e^{-q\Delta}",
              r"\widehat D_t(y + h) = S_t\, q\, e^{d_t + 0.03h},\qquad h = 0,1,2"],
         notes=[r"A continuous dividend yield \(q\) per index (SX5E 3.4%, SPX 1.7%, OMXS30 3.3%): every business day the index gives up the fraction \(1 - e^{-q\Delta}\) of its value. The vendors publish that amount as daily dividend points.",
                r"Implied dividend points per calendar year \(y+h\) move with an OU factor \(d_t\)."],
         steps=[
            ("Step 1: why the index falls by its dividends", r"""When a share pays a dividend, its price drops by about the amount paid; otherwise you could buy before, collect and sell after for a free profit. A price index is not adjusted for this, so it grows more slowly than the total return. That is why \(\mu\) in the equity block is a total-return drift and the price index grows at about \(\mu - q\)."""),
            ("Step 2: a continuous yield", r"""Real indices pay in lumps (spring for European indices, quarterly in the US). This model spreads the payout evenly instead: every business day the index gives up \(q\Delta\) of its value. With \(\Delta = 1/252\) that compounds to exactly \(e^{-q}\) over a year of 252 business days, so the year's payout is about \(S\,q\)."""),
            ("Step 3: why continuous", r"""It makes the index consistent with the forward used everywhere else: \(F = S e^{(r-q)T}\) in the vol surface's forward moneyness, in the listed options (Black-76) and in the index futures. With discrete drops that forward would be wrong around the dividend season, and the futures and option prices would not match spot plus carry. The cost is realism: no ex-dividend drops, and no seasonal pattern in the dividend data."""),
            ("Step 4: implied dividends", r"""Options and dividend futures imply what the market expects to be paid in each calendar year. The model publishes this year and the next two: today's \(S\,q\), grown 3% a year per year ahead, times \(e^{d_t}\), where \(d_t\) is an OU factor (\(\kappa = 1\), vol 10%). The market's view therefore moves with spot and on its own, and need not match what is later realised. This is the one place where dividends are not exactly the yield \(q\)."""),
         ],
         emits=["stoxx/index_dividends", "spdji/index_dividends", "nasdaqnordic/index_dividends", "volfeed/implied_dividends"]),
    dict(id="listed", title="Listed options and futures", fig="listed", layer="canonical", fig_cap="One contract, OESX MAR26 2200 C, from December 2025 to its settlement on 20 Mar 2026",
         tex=[r"\text{listed if } \big|K/S_t - 1\big| \le h(T),\qquad h = 0.15\ (T \le 3M),\ 0.25\ (T \le 1Y),\ 0.40",
              r"C_t = P(\tau)\big[F N(d_1) - K N(d_2)\big],\qquad F = S_t e^{(r-q)\tau},\qquad \sigma = \sqrt{w(\ln(K/F),\tau)/\tau}\;(1+\varepsilon')",
              r"\tau = T - t \text{ shrinks every day},\qquad C_T = (S_T - K)^+,\qquad F^{fut}_t = S_t e^{(r-q)\tau}(1+\varepsilon'')"],
         notes=[r"Fixed expiries (third Friday) and fixed strikes: the same contract is quoted every day until it expires, so positions age instead of rolling.",
                r"\(w\) is the generator's surface (real SPX smile shape on the simulated ATM level) with \(\theta\) interpolated linearly to the contract's own \(\tau\). \(\varepsilon' \sim \mathcal N(0, 0.15\%)\), \(\varepsilon'' \sim \mathcal N(0, 0.02\%)\). Prices are rounded to the exchange tick. New strikes are listed as spot moves; old ones stay."],
         steps=[
            ("Why real contracts", r"""The vendor surface is constant-maturity: its '1M 100%' point is a different option every day, so you cannot hold it. A book holds real contracts with a fixed strike and expiry, which age: \(\tau\) shrinks, moneyness drifts as spot moves, and the option ends at intrinsic. Risk and P&amp;L need that."""),
            ("Step 1: the expiry calendar", r"""Expiries are the third Friday of the month, moved back to the previous trading day on an exchange holiday. Monthly options are listed three expiries ahead, quarterly (Mar/Jun/Sep/Dec) options 24 months ahead, futures for the next three quarterlies. A new expiry appears the trading day after one expires."""),
            ("Step 2: the strike grid", r"""Strikes are on a fixed step (OESX 50 near, 100 far; SPX 50/100; OMXS30 25/50). Every day the exchange makes sure strikes exist within \(\pm h(T)\) of spot: ±15% inside three months, ±25% to a year, ±40% beyond. Strikes are added as spot moves and never removed, so a chain that has seen a rally and a sell-off has strikes far from today's spot."""),
            ("Step 3: the price", r"""Black-76 on the forward: \(F = S e^{(r-q)\tau}\) with \(r\) the OIS zero rate to expiry and \(q\) the flat dividend yield. The vol comes from the same surface as the vendor grid, with \(\theta\) interpolated linearly in \(\tau\) between the grid tenors (and scaled in proportion to \(\tau\) outside them), times small per-strike noise. Puts come from put-call parity. The settlement is rounded to the tick, with a floor of one tick."""),
            ("Step 4: expiry", r"""On the expiry day the settlement is intrinsic against that day's index close. Implied vols are published only when the price is at least two ticks and it is not expiry day, because vol backed out of a near-zero price is meaningless."""),
            ("Step 5: futures", r"""The futures price is the same forward with 2 bp noise, rounded to the tick, and settles to spot on expiry. Each exchange uses its own symbology (Eurex 'OESX MAR26 2200 C', OCC 21-character codes for SPX, Nasdaq Nordic month letters), which the canonical build maps to one contract id."""),
         ],
         emits=["eurex/daily_settlement", "cboe/spx_settlement", "cme/eod_settlement", "nasdaqnordic/derivatives_settlement"]),
    dict(id="quirks", title="Vendor quirks", fig="quirks", layer="truth", fig_cap="Every injected quirk, from the quirk log",
         tex=[r"N_{\text{missing}},\ N_{\text{outlier}} \sim \operatorname{Poisson}(2),\qquad N_{\text{correction}} \sim \operatorname{Poisson}(3)\quad\text{per dataset}",
              r"P(\text{stale print}) = 0.0004\ \text{per record}"],
         notes=[r"Outliers are fat fingers: \(\times 10\), \(\div 10\), a flipped sign or swapped digits. A correction is a second file for the same day with a later \(\texttt{ingested\_at}\).",
                r"Vendor-calendar feeds republish the previous value on local holidays (not in the quirk log; it comes from the publication rules). The checks below must find all of this without reading the log."],
         steps=[
            ("Why inject defects", r"""Real vendor data is never clean, and the point of the monitor and the canonical build is to catch what goes wrong before it reaches NAV. Each defect is drawn at random, applied after publication and written to the quirk log, so tests can check that every one is found without the checks ever reading the log."""),
            ("Missing delivery", r"""A whole file never arrives for a publication day: \(\operatorname{Poisson}(2)\) days per dataset over the five years."""),
            ("Stale print", r"""A single record repeats its previous published value instead of the new one, with probability 0.0004 per record (only where the value would have changed). Because a dataset has many records per day (the vol grid has 432), this is by far the most common quirk."""),
            ("Fat finger", r"""\(\operatorname{Poisson}(2)\) records per dataset are corrupted by ×10, ÷10, a flipped sign or a moved decimal point, and never corrected. These are the spikes the outlier check looks for."""),
            ("Late correction", r"""\(\operatorname{Poisson}(3)\) records per dataset are first published wrong by 0.2–2%, then republished correctly 1–3 days later in a second file for the same date. Both versions stay in raw; 'latest wins' picks the correction."""),
            ("Holiday republication", r"""Vendors on their own calendar (rateslink, volfeed, bondfeed) publish on days when a local market is shut and repeat the last real value for it. That is how real vendors behave, and canonical drops those rows."""),
         ],
         emits=["every raw dataset"]),
]

MONITOR = [
    dict(page="Every page: the latest-values table", fig=None, rows=[
        ("Change, rates and yields", r"100\,(x_t - x_{t-h})\ \text{bp}", "h = 1D, 1W, 1M, using the value on or before the date"),
        ("Change, levels and FX", r"100\,(x_t / x_{t-h} - 1)\ \%", ""),
        ("Change, vols", r"x_t - x_{t-h}\ \text{vol points}", ""),
    ], why=[r"""Each asset class is compared in the unit traders use: rates in basis points (values are in percent, so ×100), prices in percent, vols in vol points. 1D is the previous observation; 1W and 1M use the last value on or before that date, so holidays don't break the comparison. A 'behind' count shows how many business days a series lags the as-of date, after allowing for feeds published with a lag (overnight fixings come T+1)."""]),
    dict(page="Rates", fig="m_slope", cap="OIS 2s10s slope, bp", rows=[
        ("Policy and overnight", r"r^{p}_t \text{ (step)},\ r^{ON}_t", "riksbank, ecb, nyfed"),
        ("OIS par curve", r"R_t(T),\ R_{t-1M}(T),\ R_{t-1Y}(T)", "rateslink/ois_swaps"),
        ("2s10s slope", r"100\,\big[R_t(10Y) - R_t(2Y)\big]", "rateslink/ois_swaps"),
        ("IBOR over OIS", r"100\,\big[L^{\text{STIBOR 3M}}_t - R^{OIS}_t(3M)\big],\ 100\,\big[L^{\text{EURIBOR 6M}}_t - R^{OIS}_t(6M)\big]", "swedbankers, emmi, rateslink"),
        ("Government curves", r"y_t(T)\ \text{against}\ \ln T", "riksbank, ecb, ustreasury"),
        ("10Y yields", r"y_t(10Y)", "riksbank, ecb, ustreasury"),
    ], why=[r"""Policy rates are drawn as steps, because they only change on effective dates; the USD chart shows both ends of the target range. The overnight fixing should hug policy with a small spread, so a gap is either a real event (SOFR at month and quarter end) or a data problem. 2s10s below zero means an inverted curve: markets expect cuts. IBOR minus same-tenor OIS isolates the bank credit and liquidity premium, a classic stress gauge; fixings print around 11:00 and swaps at 16:15, so some noise is expected. Government curves are plotted against log maturity so the short end is readable."""]),
    dict(page="Bonds", fig=None, rows=[
        ("Clean price", r"\text{clean}_t\ \text{per 100}", "bondfeed/govt_bond_prices"),
        ("Yield (latest, in the table)", r"\text{solve for } y:\ \text{clean}_t + \text{AI}_t = \sum_i c\,e^{-y\tau_i} + 100\,e^{-y\tau_n}", "bondfeed/govt_bond_prices, bond_reference"),
    ], why=[r"""Prices are compared through yields because a price move means little without coupon and maturity. The yield is the single continuously compounded rate that discounts the remaining cash flows back to the dirty price (clean plus accrued), found with a root search. It is computed for the latest day of each live line."""]),
    dict(page="Equities", fig="m_dd", cap="Drawdown from running peak, %", rows=[
        ("Levels, rebased", r"100\, S_t / S_{t_0}", "*/index_close"),
        ("Drawdown", r"100\,\Big(\frac{S_t}{\max_{u\le t} S_u} - 1\Big)", "*/index_close"),
        ("Implied vs realised", r"\sigma^{RV}_t = 100\sqrt{252}\;\operatorname{sd}\big(r_{t-20},\dots,r_t\big),\quad r_t = \ln\frac{S_t}{S_{t-1}}", "*/index_close, volfeed (1M, 100%)"),
        ("Rolling correlation", r"\rho^{ab}_t = \operatorname{corr}\big(r^a, r^b\big)\ \text{over the last 63 days all three traded}", "*/index_close"),
        ("Dividends by month", r"\textstyle\sum_{t\in m} D_t", "*/index_dividends"),
        ("Implied dividends", r"\widehat D_t(y)\ \text{at}\ t,\ t-3M,\ t-1Y", "volfeed/implied_dividends"),
    ], why=[r"""Rebasing to 100 puts indices in different currencies and levels on one scale. Drawdown measures pain from the last peak, which is what risk limits care about. Realised vol is the annualised standard deviation of the last 21 daily log returns; against 1M ATM implied it shows the variance risk premium (implied usually above) and when it flips in sell-offs. Rolling 63-day correlation shows diversification failing in stress. Dividends by month follow the index level, because the index pays a continuous yield; a month that breaks that pattern is a data problem."""]),
    dict(page="Vol surfaces", fig="m_skew", cap="SX5E 3M skew, vol points", rows=[
        ("Smile by expiry", r"\sigma_t(K/S, T),\ T\in\{1M,3M,6M,1Y,2Y\}", "volfeed/equity_vol_surface"),
        ("ATM term structure", r"\sigma_t(100\%, T)\ \text{at}\ t,\ t-1M,\ t-1Y", "volfeed/equity_vol_surface"),
        ("ATM history", r"\sigma_t(100\%, 1M),\ \sigma_t(100\%, 1Y)", "volfeed/equity_vol_surface"),
        ("3M skew", r"\sigma_t(90\%, 3M) - \sigma_t(110\%, 3M)", "volfeed/equity_vol_surface"),
        ("Surface heatmap", r"\sigma_t(K/S, T)\ \text{on the full grid}", "volfeed/equity_vol_surface"),
    ], why=[r"""The smile shows the price of crash protection across strikes; the term structure shows whether stress is near (short above long, inverted) or calm (upward sloping). 90% minus 110% vol at 3M is a simple skew measure that rises when puts are bid. The heatmap makes a bad grid point stand out as a hot or cold cell."""]),
    dict(page="FX", fig="m_tri", cap="Triangulation residual, pips. The spike on 12 Feb 2025 is an injected stale EURSEK print that this chart exposes", rows=[
        ("Levels", r"X^{mid}_t", "fxfeed/spot_snapshot"),
        ("Realised vol", r"100\sqrt{252}\;\operatorname{sd}_{21d}\big(\ln X_t/X_{t-1}\big)", "fxfeed/spot_snapshot"),
        ("Triangulation", r"10^4\,\big(X^{USDSEK}_t - X^{EURSEK}_t / X^{EURUSD}_t\big)", "fxfeed/spot_snapshot"),
        ("Snapshot vs ECB fix", r"10^4\,\big(X^{snap}_t / X^{ECB}_t - 1\big)\ \text{bp}", "fxfeed/spot_snapshot, ecb/fx_reference"),
    ], why=[r"""Triangulation exploits a no-arbitrage identity: the quoted USDSEK must equal EURSEK ÷ EURUSD up to the vendor's own noise. Any print that is stale or wrong in one pair shows up as a spike, even when that pair's own series looks smooth. The snapshot-vs-fix spread compares two sources for the same rate, taken at different times, so it is noisy (a few bp) but should be centred on zero."""]),
]

CHECKS = [
    ("Latest wins", r"x(d,\text{key}) = x\ \text{from the file with}\ \max\ \texttt{ingested\_at}", "A late correction replaces the first print. Both stay in raw. Canonical logs it as applied_correction.",
     "Vendors fix mistakes by republishing, not by editing. Keeping both versions keeps the audit trail; ordering by arrival time decides which one is used."),
    ("Missing delivery", r"d \in \text{open days of the vendor calendar},\quad d \notin \{\texttt{as\_of\_date}\}", "No file for a day the vendor publishes. Reported only; canonical has no row for that day.",
     "A gap is only a problem on days the vendor should publish, so it is measured against that vendor's own holiday calendar."),
    ("Suspected outlier", r"\frac{|\Delta_t|}{\widehat{\text{MAD}}} > 12,\quad \operatorname{sign}\Delta_{t+1} = -\operatorname{sign}\Delta_t,\quad |\Delta_{t+1}| > \tfrac12|\Delta_t|", r"A spike that reverts. \(\widehat{\text{MAD}} = 1.4826\operatorname{median}|\Delta|\), floored at 0.2% of the series' median level and at one tick (the smallest move seen, capped at 1% of the level). Canonical drops it, but skips SOFR month-ends; the monitor does not.",
     r"The median absolute change is a volatility estimate that the outliers themselves cannot inflate (×1.4826 makes it match a standard deviation for normal data). A real move doesn't undo itself the next day, while a fat finger does, so requiring the reversal keeps genuine jumps. Why 0.2% of the level: a flagged spike must then be at least 12 × 0.2% = 2.4% of the level. That is well below the smallest fat finger (about 10%; ×10, ÷10 and a sign flip are far larger), but above quote noise in quiet series. A tighter floor of 1 bp of the level would let 0.12% wiggles score; on this data both give the same flags (35 of 39 injected fat fingers found), so the looser one costs nothing. The tick floor handles step series like policy rates, whose MAD is zero: they are scored against their rounding tick, not their 25 bp steps."),
    ("Stale print", r"x_t = x_{t-1}\ \text{in a series with}\ \tfrac1n\textstyle\sum_t \mathbb 1[x_t \ne x_{t-1}] \ge 0.99", "A repeat in a series that normally moves every day. Reported only; canonical keeps the value.",
     "A repeated value is only suspicious in a series that almost always moves. Policy rates, dividends and reference data are excluded, and local holidays are left out of both the share and the flags."),
    ("Holiday republication", r"x_t = x_{t-1}\ \text{and the local market is closed on}\ t", "Counted once per day per closed market. Canonical drops those rows.",
     "A value republished for a closed market is not a new observation; keeping it would put a fake zero return into risk calculations."),
    ("Arrival status", r"\text{late} \iff h_{\text{today}} > P_{90}(h) + 0.5", r"\(h\) is hours after Stockholm midnight of the publication day to the first original file (corrections excluded). The band is \(P_{10}\) to \(P_{90}\) over history.",
     "Each feed is compared with its own history rather than a fixed deadline, because feeds land at very different times of day. The extra half hour avoids false alarms from normal jitter."),
    ("Option chain (canonical only)", r"\text{fly}_k = w\,C_{k-1} + (1-w)\,C_{k+1} - C_k,\quad w = \frac{K_{k+1}-K_k}{K_{k+1}-K_{k-1}}",
     r"A print is dropped when its own butterfly is below −(4 ticks + 3%) while its neighbours' are positive and smaller in size, or the mirror case (its own fly above the tolerance, both neighbours' below minus half of it). Chain ends are dropped on a gross break of strike monotonicity. An implied vol more than 1.5 times off its neighbours' mean is dropped as off its smile.",
     "Option prices are convex in strike, so the price interpolated from the two neighbours can't be below the price itself. Time-series tests fail here, because a cheap short-dated option can triple in a day for real. The sign pattern of the three butterflies tells which print is wrong, so its good neighbours are kept."),
]

LAYERS = [
    ("truth", "Latent world", "data/_generator_truth/", "The seeded simulation: state paths, drawn parameters, the quirk log.", "tests and this page"),
    ("raw", "Raw", "data/raw/<source>/<dataset>/", "What 16 mock vendors and exchanges delivered: their units, symbols and quirks, one file per publication.", "the market data monitor and the canonical build"),
    ("canonical", "Canonical", "data/canonical/", "The contract universe and cleaned tables in decimal units, with every fix logged.", "pricing, NAV and risk"),
]


def page(F):
    tag = lambda layer: f'<span class="layer {layer}">{layer}</span>'
    css = (Path(__file__).parent / "writeup.css").read_text(encoding="utf-8")
    h = [f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>How the synthetic market and the monitor work</title>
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
  <h1>How the market works</h1>
  <p class="lede">The synthetic market behind the Risk and Reconciliation book, and the monitor that watches its data. Business days from 29 Nov 2021 to 27 Nov 2026, seed 20261128.</p>
  <nav aria-label="On this page"><a href="#layers">Where data lives</a><a href="#world">The simulated world</a><a href="#monitor">The monitor</a><a href="#checks">Data checks</a></nav>
</header>

<section id="layers">
  <h2>Where data lives</h2>
  <p class="sec-lede">Three layers. Every figure below carries the tag of the layer it was drawn from.</p>
  <ol class="flow">"""]
    for k, name, path, what, who in LAYERS:
        h.append(f'<li class="stage {k}"><div class="stage-head">{tag(k)}<h3>{name}</h3></div><code>{html.escape(path)}</code><p>{what}</p><p class="who">Read by {who}.</p></li>')
    h.append("""</ol>
  <p class="flow-note">The generator simulates the world, then plays each vendor: it turns the world into quotes in that vendor's conventions, and an ingester writes them to raw. Nothing after raw reads the truth.</p>
</section>

<section id="world">
  <h2>The simulated world</h2>
  <p class="sec-lede">Each row: the model, a picture of what it produced, and the raw datasets it feeds. \\(s_t\\) is the stress factor, \\(\\Delta = 1/252\\), OU means an Ornstein-Uhlenbeck process.</p>""")
    for b in WORLD:
        eqs = "".join(f'<div class="eq">\\[{T(t)}\\]</div>' for t in b["tex"])
        notes = "".join(f"<li>{n}</li>" for n in b["notes"])
        emits = "".join(f"<li><code>{html.escape(e)}</code></li>" for e in b["emits"])
        steps = "".join(f'<li><h4>{t}</h4><p>{d}</p></li>' for t, d in b["steps"])
        h.append(f"""<article class="block" id="{b['id']}">
  <div class="model"><h3>{b['title']}</h3>{eqs}<ul class="notes">{notes}</ul></div>
  <figure class="fig"><figcaption><span>{b['fig_cap']}</span>{tag(b['layer'])}</figcaption>{F[b['fig']]}
    <div class="emits"><span>Feeds</span><ul>{emits}</ul></div></figure>
  <details class="explain" open><summary>Step by step: why, how, and where it comes from</summary><ol class="steps">{steps}</ol></details>
</article>""")
    h.append("""</section>

<section id="monitor">
  <h2>The market data monitor</h2>
  <p class="sec-lede"><code>reports/market_data.html</code> reads <span class="layer raw">raw</span> only, the way a desk looks at vendor data before NAV runs. Charts use the latest-ingested value per key, with suspected outliers hidden (they stay in the issue log). \\(x_t\\) is the value on value date \\(t\\).</p>""")
    for p in MONITOR:
        rows = "".join(f'<tr><th scope="row">{html.escape(n)}</th><td class="tex">\\({T(t)}\\)</td><td>{f"<code>{html.escape(s)}</code>" if "/" in s or "," in s and " " not in s.split(",")[0] else html.escape(s)}</td></tr>'
                       for n, t, s in p["rows"])
        fig = f'<figure class="fig"><figcaption><span>{p["cap"]}</span>{tag("raw")}</figcaption>{F[p["fig"]]}</figure>' if p["fig"] else ""
        why = "".join(f'<p class="why">{w}</p>' for w in p.get("why", []))
        h.append(f"""<article class="mon{'' if p['fig'] else ' nofig'}"><div><h3>{p['page']}</h3>
  <table><thead><tr><th scope="col">Chart</th><th scope="col">Calculation</th><th scope="col">Reads</th></tr></thead><tbody>{rows}</tbody></table>{why}</div>{fig}</article>""")
    h.append("""<article class="mon nofig"><div><h3>Morning check and Data quality</h3>
  <p>Arrival times for every feed, the issue counts per dataset, a heatmap of issues by dataset and month, and a filterable log. The rules are in the next section.</p></div></article>
</section>

<section id="checks">
  <h2>Data checks</h2>
  <p class="sec-lede">The monitor runs these on raw and only reports. The canonical build fixes what it can (applies corrections, drops outliers, holiday republications and invalid quotes) and logs every fix to <code>data/canonical/quality/fixes.parquet</code>; stale prints and missing days are reported, not repaired. Not every check runs on every dataset: the outlier check skips dividends and bond reference data, and the stale check also skips policy rates. \\(\\Delta_t = x_t - x_{t-1}\\) within one series.</p>
  <table class="checks"><thead><tr><th scope="col">Check</th><th scope="col">Rule</th><th scope="col">Meaning</th><th scope="col">Why</th></tr></thead><tbody>""")
    for n, t, m, w in CHECKS:
        h.append(f'<tr><th scope="row">{n}</th><td class="tex">\\({T(t)}\\)</td><td>{m}</td><td class="why">{w}</td></tr>')
    h.append("""</tbody></table>
</section>
<footer><p>Generated by <code>scripts/build_writeup.py</code> from <code>data/</code>. Formulas follow <code>src/randr/marketdata/simulate.py</code>, <code>vendors.py</code>, <code>listed.py</code> and <code>src/randr/dashboard/market_data/</code>.</p></footer>
</main>
</body>
</html>""")
    return "\n".join(h)


def main():
    F = figures()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page(F), encoding="utf-8")
    print(f"wrote {OUT}: {OUT.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
