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
    o = o[o.instrument_id == "OPT.OESX.20260320.C.3050"].set_index("date").sort_index()
    ix = market.load(CANON, "index_eod", "2025-12-01", "2026-03-31")
    ix = ix[ix.instrument_id == "INDEX.SX5E"].set_index("date").close.reindex(o.index)
    F["listed"] = svg_lines([dict(name="Settlement", slot=0, x=o.index, y=o.settle_price),
                             dict(name="Intrinsic", slot=1, x=o.index, y=(ix - 3050).clip(lower=0), dash=True)],
                            label="OESX MAR26 3050 call ageing to expiry")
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
         tex=[r"\ln\frac{S_{t+\Delta}}{S_t} = \Big(\mu - \tfrac12 v_t - \lambda_t \bar k\Big)\Delta + \sqrt{v_t\Delta}\;Z_t + J_t",
              r"S_{t+\Delta} \;\leftarrow\; S_{t+\Delta} - D_{t+\Delta}",
              r"\lambda_t = \lambda_0 \min\!\Big(\tfrac1N\textstyle\sum_i v^i_t/\bar v^i,\,4\Big)^{1.5},\qquad J^i_t = a_i u^i_t \sum_{j=1}^{N_t} Y_j,\quad N_t \sim \operatorname{Poisson}(\lambda_t\Delta),\ Y_j \sim \mathcal N(m_J, s_J^2)",
              r"\operatorname{corr}(Z^i, Z^j) = c_{\text{calm}} + (c_{\text{stress}} - c_{\text{calm}})\, s_t"],
         notes=[r"Jumps are common to all indices: one arrival draw and one size, scaled per index by \(a_i \in [0.7, 1.3]\) and \(u^i_t \in [0.85, 1.15]\). \(\lambda_0 \approx 1.9\) a year at median variance, at most \(8\lambda_0\).",
                r"Each jump also kicks the fast variance factor up, and higher variance raises \(\lambda_t\), so crashes cluster. \(\bar k = e^{m_J + s_J^2/2} - 1\) compensates the drift (exactly only for \(a_i u^i_t = 1\)).",
                r"Correlation between indices rises from \(c_{\text{calm}} \approx 0.60\) to \(c_{\text{stress}} \approx 0.83\) as the stress factor \(s_t\) goes from 0 to 1.",
                r"\(D_t\) is the ex-dividend drop from the dividend model below."],
         emits=["stoxx/index_close", "spdji/index_close", "nasdaqnordic/index_close"]),
    dict(id="variance", title="Variance and stress", fig="variance", layer="truth", fig_cap="Spot vol \\(\\sqrt{v_t}\\), 5-day average",
         tex=[r"v_t = \xi_0 \exp\!\Big(\nu\alpha\big[(1-\theta)X^1_t + \theta X^2_t\big] - \tfrac12\nu^2\alpha^2 h\Big)",
              r"dX^i_t = -k_i X^i_t\,dt + dW^i_t,\qquad \operatorname{corr}(dW^1, dW^2) = \rho_{12},\quad \operatorname{corr}(dW, dZ) = \rho_{sv}",
              r"\xi_t(\tau) = \xi_0 \exp\!\Big(\nu\alpha\big[(1-\theta)e^{-k_1\tau}X^1_t + \theta e^{-k_2\tau}X^2_t\big] - \tfrac12\nu^2\alpha^2 h(\tau)\Big)",
              r"s_t = \operatorname{clip}\!\Big(\ln\big(\tfrac1N\textstyle\sum_i v^i_t/\bar v^i\big)\big/\ln 2.5,\;0,\;1\Big)"],
         notes=[r"Two-factor Bergomi: a fast factor (\(k_1 \approx 9.5\)) and a slow one (\(k_2 \approx 0.4\)). \(\rho_{sv} \approx -0.72\) gives the leverage effect. \(h\) is the stationary variance of the factor mix, so \(\mathbb E[v] = \xi_0\).",
                r"\(\xi_t(\tau)\) is the forward variance curve; it feeds the vol surface.",
                r"\(s_t\) is shared by every asset class: it widens spreads, steepens skew and raises correlations."],
         emits=["none (latent)"]),
    dict(id="ssvi", title="Implied vol surfaces", fig="ssvi", layer="raw", fig_cap="SX5E smiles on the last day, by expiry; x is strike in % of spot",
         tex=[r"\theta_t(T) = \beta \int_0^T \xi_t(u)\,du",
              r"w(k,T) = \frac{\theta}{2}\Big(1 + \rho\varphi k + \sqrt{(\varphi k + \rho)^2 + 1 - \rho^2}\Big),\qquad \varphi = \frac{\eta}{\theta^{\gamma}(1+\theta)^{1-\gamma}}",
              r"\sigma^{\text{quote}}(K,T) = \sqrt{w(k,T)/T}\;(1+\varepsilon),\qquad k = \ln\frac{K}{S} - (r-q)T",
              r"\rho_t = \operatorname{clip}\big(\rho_0 + \rho_s\, s_t + \text{OU}_t,\,-0.95,\,-0.15\big)"],
         notes=[r"SSVI per index per day. ATM total variance \(\theta\) is the Bergomi forward variance integrated to \(T\), scaled by a variance risk premium \(\beta \approx 1.05\).",
                r"Skew steepens under stress (\(\rho_s \approx -0.25\)). \(\eta\) is capped at \(1.98/(1+|\rho|)\) so the surface has no butterfly arbitrage.",
                r"\(\varepsilon \sim \mathcal N(0, 0.4\%)\) is contributor noise. 9 expiries \(\times\) 16 strikes per index."],
         emits=["volfeed/equity_vol_surface"]),
    dict(id="policy", title="Policy and overnight rates", fig="policy", layer="truth", fig_cap="SEK: policy rate, SWESTR and the latent neutral rate, %",
         tex=[r"g_t = r^{n}_t - r^{p}_t,\qquad P(\text{move at a meeting}) = \Big(1 + e^{-(|g_t| - h)/8\,\text{bp}}\Big)^{-1}",
              r"r^{n}_t = \bar r + M_t - c\,\bar s_t,\qquad \bar s_t = \operatorname{EWMA}_{40d}(s_t)",
              r"r^{ON}_t = r^{p}_t + \delta + u_t,\qquad u_t = 0.6\,u_{t-1} + 0.8\,\text{bp}\cdot\epsilon_t"],
         notes=[r"Central banks move only on meeting dates, by 25, 50 or 75 bp depending on \(|g_t|\). The hurdle \(h\) is 30 bp, or 75 bp to reverse the last move.",
                r"\(M_t\) is a macro factor (OU, correlated across currencies). Persistent stress lowers the neutral rate. No floor at zero.",
                r"SOFR also gets month-end and quarter-end spikes."],
         emits=["riksbank/policy_rate", "riksbank/swestr", "ecb/policy_rates", "ecb/estr", "nyfed/fed_funds_target", "nyfed/sofr"]),
    dict(id="curves", title="Yield curves", fig="curves", layer="raw", fig_cap="OIS par curves on the last day, log maturity axis",
         tex=[r"z(\tau) = \beta_0 + \beta_1 L(\tau) + \beta_2\big(L(\tau) - e^{-\tau/\lambda}\big),\qquad L(\tau) = \frac{1-e^{-\tau/\lambda}}{\tau/\lambda},\qquad \beta_1 = r^{ON}_t - \beta_0",
              r"R^{OIS}(T) = \frac{1 - P(T)}{\sum_i \delta_i P(t_i)},\qquad P(\tau) = e^{-z(\tau)\tau}",
              r"z^{gov}(\tau) = z(\tau) - \text{sp}_t(\tau),\qquad \text{sp}_t = \text{sp}^{0} + \text{OU}_t + 8\,\text{bp}\cdot s_t",
              r"R^{IBOR}(T) = R^{OIS}(T) + \frac{\sum_j \delta_j P(t_j)\, b_t(t_j)}{\sum_i \delta_i P(t_i)},\qquad b_t = b^{0}\big(1 + (m-1)s_t\big) + \text{OU}_t"],
         notes=[r"Nelson-Siegel OIS zero curve per currency. The short end is pinned to the overnight rate; \(\beta_0\) tracks the neutral rate plus a term premium, \(\beta_2\) is OU.",
                r"Government curves sit below OIS by a swap spread; IBOR swaps sit above OIS by a tenor basis \(b\). Both widen with stress. Money-market fixings use the same curves."],
         emits=["rateslink/ois_swaps", "rateslink/ibor_swaps", "riksbank/govt_yields", "ecb/aaa_yield_curve", "ustreasury/par_yield_curve", "swedbankers/stibor", "emmi/euribor"]),
    dict(id="fx", title="FX", fig="fx", layer="truth", fig_cap="EURSEK",
         tex=[r"X_t = \bar X\, e^{x_t},\qquad x_t = x_{t-1} e^{-0.35\Delta} + \sigma_t\sqrt{\Delta}\, z_t - \beta_J J_t",
              r"\sigma_t = \sigma\,\big(v_t/\bar v\big)^{\beta_v},\qquad z_t = c\,\bar Z^{eq}_t + \sqrt{1-c^2}\,\epsilon_t",
              r"X^{USDSEK}_t = X^{EURSEK}_t / X^{EURUSD}_t"],
         notes=[r"EURSEK and EURUSD are simulated as slowly mean-reverting log deviations; USDSEK is the cross. SEK weakens in equity sell-offs (\(c\), \(\beta_J\)).",
                r"The vendor adds its own small noise per cross and a bid/ask spread that widens with stress, so the cross does not tie out exactly."],
         emits=["fxfeed/spot_snapshot", "ecb/fx_reference"]),
    dict(id="bonds", title="Government bonds", fig="bonds", layer="truth", fig_cap="Clean price per 100; each line pulls to par at maturity",
         tex=[r"\text{dirty}_t = \sum_i c\, e^{-(z^{gov}(\tau_i) + \varepsilon_t)\tau_i} + 100\, e^{-(z^{gov}(\tau_n) + \varepsilon_t)\tau_n}",
              r"\text{AI}_t = c\,\frac{t - t_{\text{prev}}}{t_{\text{next}} - t_{\text{prev}}},\qquad \text{clean}_t = \text{dirty}_t - \text{AI}_t"],
         notes=[r"14 invented SGB and DBR lines, annual coupons. \(\varepsilon_t\) is an OU richness term per bond, so each bond trades at a small spread to the curve."],
         emits=["bondfeed/govt_bond_prices", "bondfeed/bond_reference"]),
    dict(id="divs", title="Dividends", fig="divs", layer="truth", fig_cap="SX5E index points going ex-dividend, per month",
         tex=[r"D_t = S_t\, q\, w_t\, L_t,\qquad L_t \sim \operatorname{LogN},\qquad \textstyle\sum_{t\in\text{year}} w_t = 1",
              r"\widehat D_t(y + h) = S_t\, q\, e^{d_t + 0.03h},\qquad h = 0,1,2"],
         notes=[r"\(w_t\) is a seasonal profile: a spring peak for SX5E (day 125) and OMXS30 (day 110), four quarterly bumps for SPX. \(q\) is the index dividend yield.",
                r"Implied dividend points per calendar year \(y+h\) move with an OU factor \(d_t\)."],
         emits=["stoxx/index_dividends", "spdji/index_dividends", "nasdaqnordic/index_dividends", "volfeed/implied_dividends"]),
    dict(id="listed", title="Listed options and futures", fig="listed", layer="canonical", fig_cap="One contract, OESX MAR26 3050 C: listed 19 Dec 2025, settled 20 Mar 2026",
         tex=[r"\text{listed if } \big|K/S_t - 1\big| \le h(T),\qquad h = 0.15\ (T \le 3M),\ 0.25\ (T \le 1Y),\ 0.40",
              r"C_t = P(\tau)\big[F N(d_1) - K N(d_2)\big],\qquad F = S_t e^{(r-q)\tau},\qquad \sigma = \sqrt{w(k,\tau)/\tau}",
              r"\tau = T - t \text{ shrinks every day},\qquad C_T = (S_T - K)^+,\qquad F^{fut}_t = S_t e^{(r-q)\tau}"],
         notes=[r"Fixed expiries (third Friday) and fixed strikes: the same contract is quoted every day until it expires, so positions age instead of rolling.",
                r"\(w\) is the SSVI total variance at the contract's own \(\tau\). Prices are rounded to the exchange tick. New strikes are listed as spot moves; old ones stay."],
         emits=["eurex/daily_settlement", "cboe/spx_settlement", "cme/eod_settlement", "nasdaqnordic/derivatives_settlement"]),
    dict(id="quirks", title="Vendor quirks", fig="quirks", layer="truth", fig_cap="Every injected quirk, from the quirk log",
         tex=[r"N_{\text{missing}},\ N_{\text{outlier}} \sim \operatorname{Poisson}(2),\qquad N_{\text{correction}} \sim \operatorname{Poisson}(3)\quad\text{per dataset}",
              r"P(\text{stale print}) = 0.0004\ \text{per record}"],
         notes=[r"Outliers are fat fingers: \(\times 10\), \(\div 10\), a flipped sign or swapped digits. A correction is a second file for the same day with a later \(\texttt{ingested\_at}\).",
                r"Vendor-calendar feeds republish the previous value on local holidays. The checks below must find all of this without reading the log."],
         emits=["every raw dataset"]),
]

MONITOR = [
    dict(page="Every page: the latest-values table", fig=None, rows=[
        ("Change, rates and yields", r"100\,(x_t - x_{t-h})\ \text{bp}", "h = 1D, 1W, 1M, using the value on or before the date"),
        ("Change, levels and FX", r"100\,(x_t / x_{t-h} - 1)\ \%", ""),
        ("Change, vols", r"x_t - x_{t-h}\ \text{vol points}", ""),
    ]),
    dict(page="Rates", fig="m_slope", cap="OIS 2s10s slope, bp", rows=[
        ("Policy and overnight", r"r^{p}_t \text{ (step)},\ r^{ON}_t", "riksbank, ecb, nyfed"),
        ("OIS par curve", r"R_t(T),\ R_{t-1M}(T),\ R_{t-1Y}(T)", "rateslink/ois_swaps"),
        ("2s10s slope", r"100\,\big[R_t(10Y) - R_t(2Y)\big]", "rateslink/ois_swaps"),
        ("IBOR over OIS", r"100\,\big[L^{\text{STIBOR 3M}}_t - R^{OIS}_t(3M)\big],\ 100\,\big[L^{\text{EURIBOR 6M}}_t - R^{OIS}_t(6M)\big]", "swedbankers, emmi, rateslink"),
        ("Government curves", r"y_t(T)\ \text{against}\ \ln T", "riksbank, ecb, ustreasury"),
        ("10Y yields", r"y_t(10Y)", "riksbank, ecb, ustreasury"),
    ]),
    dict(page="Bonds", fig=None, rows=[
        ("Clean price", r"\text{clean}_t\ \text{per 100}", "bondfeed/govt_bond_prices"),
        ("Yield", r"\text{solve for } y:\ \text{clean}_t + \text{AI}_t = \sum_i c\,e^{-y\tau_i} + 100\,e^{-y\tau_n}", "bondfeed/govt_bond_prices, bond_reference"),
    ]),
    dict(page="Equities", fig="m_dd", cap="Drawdown from running peak, %", rows=[
        ("Levels, rebased", r"100\, S_t / S_{t_0}", "*/index_close"),
        ("Drawdown", r"100\,\Big(\frac{S_t}{\max_{u\le t} S_u} - 1\Big)", "*/index_close"),
        ("Implied vs realised", r"\sigma^{RV}_t = 100\sqrt{252}\;\operatorname{sd}\big(r_{t-20},\dots,r_t\big),\quad r_t = \ln\frac{S_t}{S_{t-1}}", "*/index_close, volfeed (1M, 100%)"),
        ("Rolling correlation", r"\rho^{ab}_t = \operatorname{corr}\big(r^a, r^b\big)\ \text{over the last 63 days}", "*/index_close"),
        ("Dividends by month", r"\textstyle\sum_{t\in m} D_t", "*/index_dividends"),
        ("Implied dividends", r"\widehat D_t(y)\ \text{at}\ t,\ t-3M,\ t-1Y", "volfeed/implied_dividends"),
    ]),
    dict(page="Vol surfaces", fig="m_skew", cap="SX5E 3M skew, vol points", rows=[
        ("Smile by expiry", r"\sigma_t(K/S, T),\ T\in\{1M,3M,6M,1Y,2Y\}", "volfeed/equity_vol_surface"),
        ("ATM term structure", r"\sigma_t(100\%, T)\ \text{at}\ t,\ t-1M,\ t-1Y", "volfeed/equity_vol_surface"),
        ("ATM history", r"\sigma_t(100\%, 1M),\ \sigma_t(100\%, 1Y)", "volfeed/equity_vol_surface"),
        ("3M skew", r"\sigma_t(90\%, 3M) - \sigma_t(110\%, 3M)", "volfeed/equity_vol_surface"),
        ("Surface heatmap", r"\sigma_t(K/S, T)\ \text{on the full grid}", "volfeed/equity_vol_surface"),
    ]),
    dict(page="FX", fig="m_tri", cap="Triangulation residual, pips. The spike on 12 Feb 2025 is an injected stale EURSEK print that this chart exposes", rows=[
        ("Levels", r"X^{mid}_t", "fxfeed/spot_snapshot"),
        ("Realised vol", r"100\sqrt{252}\;\operatorname{sd}_{21d}\big(\ln X_t/X_{t-1}\big)", "fxfeed/spot_snapshot"),
        ("Triangulation", r"10^4\,\big(X^{USDSEK}_t - X^{EURSEK}_t / X^{EURUSD}_t\big)", "fxfeed/spot_snapshot"),
        ("Snapshot vs ECB fix", r"10^4\,\big(X^{snap}_t / X^{ECB}_t - 1\big)\ \text{bp}", "fxfeed/spot_snapshot, ecb/fx_reference"),
    ]),
]

CHECKS = [
    ("Latest wins", r"x(d,\text{key}) = x\ \text{from the file with}\ \max\ \texttt{ingested\_at}", "A late correction replaces the first print. Both stay in raw."),
    ("Missing delivery", r"d \in \text{open days of the vendor calendar},\quad d \notin \{\texttt{as\_of\_date}\}", "No file for a day the vendor publishes."),
    ("Suspected outlier", r"\frac{|\Delta_t|}{\widehat{\text{MAD}}} > 12,\quad \operatorname{sign}\Delta_{t+1} = -\operatorname{sign}\Delta_t,\quad |\Delta_{t+1}| > \tfrac12|\Delta_t|", r"A spike that reverts. \(\widehat{\text{MAD}} = 1.4826\operatorname{median}|\Delta|\), floored at 0.2% of the level and one tick."),
    ("Stale print", r"x_t = x_{t-1}\ \text{in a series with}\ \tfrac1n\textstyle\sum_t \mathbb 1[x_t \ne x_{t-1}] \ge 0.99", "A repeat in a series that normally moves every day."),
    ("Holiday republication", r"x_t = x_{t-1}\ \text{and the local market is closed on}\ t", "Counted once per day per closed market."),
    ("Arrival status", r"\text{late} \iff h_{\text{today}} > P_{90}(h) + 0.5", r"\(h\) is hours after Stockholm midnight of the publication day to the first file. The band is \(P_{10}\) to \(P_{90}\) over history."),
    ("Option chain (canonical only)", r"\text{fly}_k = w\,C_{k-1} + (1-w)\,C_{k+1} - C_k,\quad w = \frac{K_{k+1}-K_k}{K_{k+1}-K_{k-1}}", "A print is dropped when its own butterfly is below −(4 ticks + 3%) while its neighbours' are positive, or the mirror case."),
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
        h.append(f"""<article class="block" id="{b['id']}">
  <div class="model"><h3>{b['title']}</h3>{eqs}<ul class="notes">{notes}</ul></div>
  <figure class="fig"><figcaption><span>{b['fig_cap']}</span>{tag(b['layer'])}</figcaption>{F[b['fig']]}
    <div class="emits"><span>Feeds</span><ul>{emits}</ul></div></figure>
</article>""")
    h.append("""</section>

<section id="monitor">
  <h2>The market data monitor</h2>
  <p class="sec-lede"><code>reports/market_data.html</code> reads <span class="layer raw">raw</span> only, the way a desk looks at vendor data before NAV runs. Charts use the latest-ingested value per key, with suspected outliers hidden (they stay in the issue log). \\(x_t\\) is the value on value date \\(t\\).</p>""")
    for p in MONITOR:
        rows = "".join(f'<tr><th scope="row">{html.escape(n)}</th><td class="tex">\\({T(t)}\\)</td><td>{f"<code>{html.escape(s)}</code>" if "/" in s or "," in s and " " not in s.split(",")[0] else html.escape(s)}</td></tr>'
                       for n, t, s in p["rows"])
        fig = f'<figure class="fig"><figcaption><span>{p["cap"]}</span>{tag("raw")}</figcaption>{F[p["fig"]]}</figure>' if p["fig"] else ""
        h.append(f"""<article class="mon{'' if p['fig'] else ' nofig'}"><div><h3>{p['page']}</h3>
  <table><thead><tr><th scope="col">Chart</th><th scope="col">Calculation</th><th scope="col">Reads</th></tr></thead><tbody>{rows}</tbody></table></div>{fig}</article>""")
    h.append("""<article class="mon nofig"><div><h3>Morning check and Data quality</h3>
  <p>Arrival times for every feed, the issue counts per dataset, a heatmap of issues by dataset and month, and a filterable log. The rules are in the next section.</p></div></article>
</section>

<section id="checks">
  <h2>Data checks</h2>
  <p class="sec-lede">The monitor runs these on raw. The canonical build applies the same rules and logs every fix to <code>data/canonical/quality/fixes.parquet</code>. \\(\\Delta_t = x_t - x_{t-1}\\) within one series.</p>
  <table class="checks"><thead><tr><th scope="col">Check</th><th scope="col">Rule</th><th scope="col">Meaning</th></tr></thead><tbody>""")
    for n, t, m in CHECKS:
        h.append(f'<tr><th scope="row">{n}</th><td class="tex">\\({T(t)}\\)</td><td>{m}</td></tr>')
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
