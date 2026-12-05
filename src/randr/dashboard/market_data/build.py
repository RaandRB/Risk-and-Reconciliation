"""Build reports/market_data.html: one static file, data inlined as JSON, rendered client-side as inline SVG (no chart library).

The page wears the shared RandR look (css/randr.css, docs/style.md). Only data/raw is read. Charts hide spike-and-revert prints (they stay in the issue log);
SOFR is shown uncleaned because its month- and quarter-end spikes are genuine.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from randr.dashboard import style

from .data import META, MarketData, section_of

HERE = Path(__file__).parent
OIS = {"SEK": "SEK_SWESTR_OIS", "EUR": "EUR_ESTR_OIS", "USD": "USD_SOFR_OIS"}
INDEX_SRC = {"SX5E": "stoxx", "SPX": "spdji", "OMXS30": "nasdaqnordic"}
INDEX_NAME = {"SX5E": "Euro Stoxx 50", "SPX": "S&P 500", "OMXS30": "OMX Stockholm 30"}
VOL_TENORS = ["1W", "1M", "2M", "3M", "6M", "9M", "1Y", "18M", "2Y"]
CURVE_TENORS = ["1W", "1M", "3M", "6M", "9M", "1Y", "18M", "2Y", "3Y", "4Y", "5Y", "7Y", "10Y", "12Y", "15Y", "20Y", "30Y"]


# ------------------------------------------------------------------ payload helpers
def ts(s: pd.Series, nd: int = 4) -> dict:
    s = s.dropna()
    return {"x": s.index.strftime("%Y-%m-%d").tolist(), "y": np.round(s.values.astype(float), nd).tolist()}


def series(name, s, slot, nd=4, shape="linear", dash=None):
    return {"name": name, "slot": slot, "shape": shape, "dash": dash, **ts(s, nd)}


def chart(cid, title, sub, source, kind="time", unit="", series_=(), **kw):
    return {"id": cid, "title": title, "sub": sub, "source": source, "kind": kind, "unit": unit, "series": list(series_), **kw}


def years(t: str) -> float:
    t = t.strip()
    if t.endswith("Mo"):
        return float(t.split()[0]) / 12
    if t.endswith("Yr"):
        return float(t.split()[0])
    n, u = float(t[:-1]), t[-1]
    return n / 52 if u == "W" else n / 12 if u == "M" else n


def at_or_before(s: pd.Series, day):
    s = s[s.index <= day]
    return (s.index[-1], s.iloc[-1]) if len(s) else (None, np.nan)


def change(s: pd.Series, offset) -> float:
    s = s.dropna()
    if len(s) < 2:
        return np.nan
    last = s.index[-1]
    if offset == "1D":
        return s.iloc[-1] - s.iloc[-2]
    _, v = at_or_before(s, last - offset)
    return s.iloc[-1] - v


def snap_row(label, s, kind, src, lag_days=0, asof=None, nd=3):
    """kind: rate (changes in bp), level (changes in %), vol (changes in vol points), fx (changes in %)."""
    s = s.dropna()
    last = s.index[-1]
    ch = [change(s, o) for o in ("1D", pd.DateOffset(weeks=1), pd.DateOffset(months=1))]
    if kind in ("level", "fx"):
        base = [s.iloc[-1] - c for c in ch]
        ch = [100 * c / b if b else np.nan for c, b in zip(ch, base)]
    elif kind == "rate":
        ch = [100 * c for c in ch]
    behind = int(np.busday_count(last.date(), asof.date())) if asof is not None else 0
    return {"label": label, "value": round(float(s.iloc[-1]), nd), "date": last.strftime("%Y-%m-%d"), "kind": kind,
            "chg": [None if np.isnan(c) else round(float(c), 2) for c in ch], "source": src,
            "behind": max(0, behind - lag_days)}


# ------------------------------------------------------------------ sections
def rates(M: MarketData):
    A = M.asof
    s_pol = {"SEK": M.clean(M.s("riksbank", "policy_rate", "RIKSBANK_POLICY")), "EUR": M.clean(M.s("ecb", "policy_rates", "ECB_DFR")),
             "USD": M.clean(M.s("nyfed", "fed_funds_target", "FFTR", "upper"))}
    s_on = {"SEK": M.clean(M.s("riksbank", "swestr", "SWESTR")), "EUR": M.clean(M.s("ecb", "estr", "ESTR")),
            "USD": M.s("nyfed", "sofr", "SOFR")}
    ois = lambda c, t: M.clean(M.s("rateslink", "ois_swaps", f"{OIS[c]}_{t}"))
    rows = [
        snap_row("Riksbank policy rate", s_pol["SEK"], "rate", "riksbank", asof=A),
        snap_row("SWESTR", s_on["SEK"], "rate", "riksbank", 1, A),
        snap_row("ECB deposit facility", s_pol["EUR"], "rate", "ecb", asof=A),
        snap_row("€STR", s_on["EUR"], "rate", "ecb", 1, A),
        snap_row("Fed funds target, upper", s_pol["USD"], "rate", "nyfed", asof=A),
        snap_row("SOFR", s_on["USD"], "rate", "nyfed", 1, A),
        snap_row("STIBOR 3M", M.clean(M.s("swedbankers", "stibor", "STIBOR3M")), "rate", "swedbankers", asof=A),
        snap_row("EURIBOR 6M", M.clean(M.s("emmi", "euribor", "EURIBOR6M")), "rate", "emmi", asof=A),
    ]
    for c in OIS:
        rows += [snap_row(f"{c} OIS 2Y", ois(c, "2Y"), "rate", "rateslink", asof=A),
                 snap_row(f"{c} OIS 10Y", ois(c, "10Y"), "rate", "rateslink", asof=A)]
    rows += [snap_row("Sweden 10Y govt", M.clean(M.s("riksbank", "govt_yields", "SE_GVB_10Y")), "rate", "riksbank", asof=A),
             snap_row("Euro AAA 10Y spot", M.clean(M.s("ecb", "aaa_yield_curve", "YC_AAA_SR_10Y")), "rate", "ecb", 1, A),
             snap_row("US Treasury 10Y", M.clean(M.s("ustreasury", "par_yield_curve", "10 Yr")), "rate", "ustreasury", asof=A)]

    ch = []
    names = {"SEK": ("Riksbank policy rate", "SWESTR", "riksbank policy_rate, swestr"),
             "EUR": ("ECB deposit rate", "€STR", "ecb policy_rates, estr"),
             "USD": ("Fed funds target", "SOFR", "nyfed fed_funds_target, sofr")}
    for c in OIS:
        p, o, src = names[c]
        ss = [series(p if c != "USD" else "Target upper", s_pol[c], 0, shape="hv")]
        if c == "USD":
            ss.append(series("Target lower", M.clean(M.s("nyfed", "fed_funds_target", "FFTR", "lower")), 0, shape="hv", dash="dot"))
        ss.append(series(o, s_on[c], 1))
        ch.append(chart(f"pol-{c}", f"{c} policy and overnight rate",
                        "Overnight fixing by value date; it is published the next business day." + (
                            " SOFR keeps its month-end spikes: they are real, not bad prints." if c == "USD" else ""),
                        src, unit="%", series_=ss, zero=True))
    oisd = M.cur[("rateslink", "ois_swaps")]
    for k, c in enumerate(OIS):
        piv = oisd[oisd.ticker.str.startswith(OIS[c])].pivot_table(index="value_date", columns="tenor", values="value")
        piv = piv.reindex(columns=[t for t in CURVE_TENORS if t in piv.columns])
        last = piv.index[-1]
        ss = []
        for j, (nm, d) in enumerate((("Latest", last), ("1 month ago", last - pd.DateOffset(months=1)), ("1 year ago", last - pd.DateOffset(years=1)))):
            row = piv[piv.index <= d].iloc[-1]
            ss.append({"name": f"{nm}, {row.name:%-d %b %Y}", "slot": j, "x": list(row.index), "y": np.round(row.values, 4).tolist()})
        ch.append(chart(f"ois-{c}", f"{c} OIS par curve", "Par swap rate by tenor, latest against one month and one year earlier.",
                        "rateslink ois_swaps", kind="curve", unit="%", series_=ss, zero=True))
    ch.append(chart("slope", "OIS 2s10s slope", "10Y minus 2Y OIS par rate in basis points. Below zero means the curve is inverted.",
                    "rateslink ois_swaps", unit=" bp", zero=True,
                    series_=[series(c, 100 * (ois(c, "10Y") - ois(c, "2Y")).dropna(), k, 1) for k, c in enumerate(OIS)]))
    b1 = 100 * (M.clean(M.s("swedbankers", "stibor", "STIBOR3M")) - ois("SEK", "3M")).dropna()
    b2 = 100 * (M.clean(M.s("emmi", "euribor", "EURIBOR6M")) - ois("EUR", "6M")).dropna()
    ch.append(chart("basis", "IBOR over OIS", "Fixing minus the same-tenor OIS rate in basis points. Fixings print at 11:00, swaps are the 15:00 Stockholm snapshot, so expect some noise.",
                    "swedbankers stibor, emmi euribor, rateslink ois_swaps", unit=" bp", zero=True,
                    series_=[series("STIBOR 3M", b1, 0, 1), series("EURIBOR 6M", b2, 1, 1)]))
    gv = []
    for k, (nm, key, conv) in enumerate((("Sweden, par", ("riksbank", "govt_yields"), None),
                                         ("Euro AAA, zero", ("ecb", "aaa_yield_curve"), None),
                                         ("US Treasury, par", ("ustreasury", "par_yield_curve"), None))):
        d = M.cur[key]
        d = d[d.value_date == d.value_date.max()].assign(T=lambda x: x.tenor.map(years)).sort_values("T")
        gv.append({"name": f"{nm}, {d.value_date.iloc[0]:%-d %b}", "slot": k, "x": d["T"].round(4).tolist(),
                   "y": d.value.round(4).tolist(), "text": d.tenor.tolist()})
    ch.append(chart("govt", "Government curves, latest", "Benchmark yields by maturity on a log scale.",
                    "riksbank govt_yields, ecb aaa_yield_curve, ustreasury par_yield_curve", kind="curve", unit="%", series_=gv, logx=True))
    ch.append(chart("govt10", "10-year government yields", "Sweden and US are par yields; the euro curve is the ECB AAA spot rate.",
                    "riksbank, ecb, ustreasury", unit="%", series_=[
                        series("Sweden", M.clean(M.s("riksbank", "govt_yields", "SE_GVB_10Y")), 0),
                        series("Euro AAA", M.clean(M.s("ecb", "aaa_yield_curve", "YC_AAA_SR_10Y")), 1),
                        series("United States", M.clean(M.s("ustreasury", "par_yield_curve", "10 Yr")), 2)]))
    return rows, ch


def _ytm(clean, acc, cpn, mat, day):
    cds = [mat]
    while cds[-1] > day:
        cds.append(cds[-1] - pd.DateOffset(years=1))
    t = np.array(sorted((c - day).days / 365.0 for c in cds if c > day))
    f = lambda y: (cpn * np.exp(-y * t)).sum() + 100 * np.exp(-y * t[-1]) - (clean + acc)
    try:
        return brentq(f, -0.05, 0.25)
    except ValueError:
        return np.nan


def bonds(M: MarketData):
    px, ref = M.cur[("bondfeed", "govt_bond_prices")], M.cur[("bondfeed", "bond_reference")]
    refv = lambda b, f: ref[(ref.ticker == b) & (ref.field == f)].value.iloc[-1]
    rows, ch = [], []
    for ccy, title, who in (("SEK", "Swedish government bonds", "Riksgälden"), ("EUR", "German government bonds", "Finanzagentur")):
        d = px[(px.currency == ccy) & (px.field == "clean_price")]
        tick = sorted(d.ticker.unique(), key=lambda b: refv(b, "maturity_yyyymmdd"))
        ss = []
        for k, b in enumerate(tick):
            s = M.clean(d[d.ticker == b].set_index("value_date").value.sort_index())
            ss.append(series(b, s, k % 8, 3))
            cpn, mat = refv(b, "coupon"), pd.Timestamp(str(int(refv(b, "maturity_yyyymmdd"))))
            iss = pd.Timestamp(str(int(refv(b, "issue_yyyymmdd"))))
            acc = px[(px.ticker == b) & (px.field == "accrued")].set_index("value_date").value
            last = s.index[-1]
            live = mat > M.asof
            y = _ytm(s.iloc[-1], acc.get(last, 0.0), cpn, mat, last) if live else np.nan
            rows.append({"bond": b, "ccy": ccy, "coupon": round(float(cpn), 3), "issue": f"{iss:%Y-%m-%d}", "maturity": f"{mat:%Y-%m-%d}",
                         "date": f"{last:%Y-%m-%d}", "clean": round(float(s.iloc[-1]), 3) if live else None,
                         "chg": round(float(s.iloc[-1] - s.iloc[-2]), 3) if live and len(s) > 1 else None,
                         "accrued": round(float(acc.get(last, np.nan)), 4) if live else None,
                         "ytm": round(100 * float(y), 3) if live and not np.isnan(y) else None, "live": bool(live)})
        ch.append(chart(f"bonds-{ccy}", title, f"Clean price per 100 nominal. Lines start at issue and stop at maturity. Issuer: {who} (invented lines).",
                        "bondfeed govt_bond_prices", unit="", series_=ss, wide=True, legend_only=True))
    return rows, ch


def equity(M: MarketData):
    A = M.asof
    closes = {k: M.clean(M.s(v, "index_close", k)) for k, v in INDEX_SRC.items()}
    rows = []
    for k, s in closes.items():
        rows.append(snap_row(INDEX_NAME[k], s, "level", INDEX_SRC[k], asof=A, nd=2))
    for k in closes:
        rows.append(snap_row(f"{k} 1M at-the-money vol", M.clean(M.s("volfeed", "equity_vol_surface", k, tenor="1M", strike=100.0)), "vol", "volfeed", asof=A, nd=2))
    ch = [chart("eq-level", "Index levels, rebased", "Price index in local currency, first observation = 100. Dividends not reinvested.",
                "stoxx, spdji, nasdaqnordic index_close", series_=[series(k, 100 * s / s.iloc[0], j, 2) for j, (k, s) in enumerate(closes.items())]),
          chart("eq-dd", "Drawdown from running peak", "Percent below the highest close so far.", "index_close", unit="%", zero=True,
                series_=[series(k, 100 * (s / s.cummax() - 1), j, 2) for j, (k, s) in enumerate(closes.items())])]
    for j, (k, s) in enumerate(closes.items()):
        rv = np.log(s).diff().rolling(21).std() * np.sqrt(252) * 100
        iv = M.clean(M.s("volfeed", "equity_vol_surface", k, tenor="1M", strike=100.0))
        ch.append(chart(f"ivrv-{k}", f"{k} implied and realised vol", "1M at-the-money implied against 21-day realised, annualised.",
                        "volfeed equity_vol_surface, index_close", unit="%",
                        series_=[series("1M implied", iv, 0, 2), series("21d realised", rv, 1, 2)]))
    rets = pd.DataFrame({k: np.log(s).diff() for k, s in closes.items()}).dropna()
    ch.append(chart("eq-corr", "Rolling 3-month correlation", "63-day correlation of daily log returns on days all three markets traded.",
                    "index_close", zero=True, series_=[series(f"{a} and {b}", rets[a].rolling(63).corr(rets[b]), j, 3)
                                                      for j, (a, b) in enumerate((("SX5E", "SPX"), ("SX5E", "OMXS30"), ("SPX", "OMXS30")))]))
    for j, k in enumerate(closes):
        dv = M.s(INDEX_SRC[k], "index_dividends", k)
        m = dv.groupby(dv.index.to_period("M")).sum()
        m.index = m.index.to_timestamp()
        ch.append(chart(f"div-{k}", f"{k} dividends by month", "Index points going ex-dividend, summed per calendar month.",
                        f"{INDEX_SRC[k]} index_dividends", kind="bar", unit=" pts", series_=[series(k, m, j, 2)]))
    idv = M.cur[("volfeed", "implied_dividends")]
    for j, k in enumerate(closes):
        d = idv[idv.ticker == k].pivot_table(index="value_date", columns="tenor", values="value")
        last = d.index[-1]
        ss = []
        for i, (nm, day) in enumerate((("Latest", last), ("3 months ago", last - pd.DateOffset(months=3)), ("1 year ago", last - pd.DateOffset(years=1)))):
            r = d[d.index <= day].iloc[-1].dropna()
            ss.append({"name": f"{nm}, {r.name:%-d %b %Y}", "slot": i, "x": list(r.index), "y": np.round(r.values, 2).tolist()})
        ch.append(chart(f"idiv-{k}", f"{k} implied dividends by year", "Index points expected per calendar year, implied from options.",
                        "volfeed implied_dividends", kind="curve", unit=" pts", series_=ss))
    return rows, ch


def vol(M: MarketData):
    surf = M.cur[("volfeed", "equity_vol_surface")]
    ch = []
    for k in INDEX_SRC:
        d = surf[surf.ticker == k]
        last = d.value_date.max()
        L = d[d.value_date == last]
        piv = L.pivot_table(index="tenor", columns="strike", values="value").reindex(VOL_TENORS)
        smile = [{"name": t, "slot": i, "x": piv.columns.tolist(), "y": np.round(piv.loc[t].values, 3).tolist()}
                 for i, t in enumerate(["1M", "3M", "6M", "1Y", "2Y"])]
        ch.append(chart(f"smile-{k}", "Smile by expiry", f"Implied vol against strike in percent of spot, {last:%-d %b %Y}.",
                        "volfeed equity_vol_surface", kind="curve", unit="%", series_=smile, group=k, xunit="% of spot"))
        atm = d[d.strike == 100.0].pivot_table(index="value_date", columns="tenor", values="value").reindex(columns=VOL_TENORS)
        term = []
        for i, (nm, day) in enumerate((("Latest", last), ("1 month ago", last - pd.DateOffset(months=1)), ("1 year ago", last - pd.DateOffset(years=1)))):
            r = atm[atm.index <= day].iloc[-1]
            term.append({"name": f"{nm}, {r.name:%-d %b %Y}", "slot": i, "x": VOL_TENORS, "y": np.round(r.values, 3).tolist()})
        ch.append(chart(f"term-{k}", "At-the-money term structure", "Inverted (short above long) is what stress looks like.",
                        "volfeed equity_vol_surface", kind="curve", unit="%", series_=term, group=k))
        ch.append(chart(f"atmh-{k}", "At-the-money history", "1M and 1Y at-the-money implied vol.", "volfeed equity_vol_surface", unit="%", group=k,
                        series_=[series("1M", M.clean(atm["1M"]), 0, 2), series("1Y", M.clean(atm["1Y"]), 1, 2)]))
        p90 = M.clean(d[(d.tenor == "3M") & (d.strike == 90.0)].set_index("value_date").value.sort_index())
        p110 = M.clean(d[(d.tenor == "3M") & (d.strike == 110.0)].set_index("value_date").value.sort_index())
        ch.append(chart(f"skew-{k}", "3M skew", "90% strike vol minus 110% strike vol, in vol points.", "volfeed equity_vol_surface", unit=" pts", group=k,
                        series_=[series("90 minus 110", (p90 - p110).dropna(), 0, 2)]))
        ch.append(chart(f"surf-{k}", "Latest surface", f"Implied vol by expiry and strike, {last:%-d %b %Y}.", "volfeed equity_vol_surface",
                        kind="heat", unit="%", group=k, wide=True,
                        heat={"x": [f"{s:g}%" for s in piv.columns], "y": VOL_TENORS, "z": np.round(piv.values, 2).tolist()}))
    return [], ch


def fx(M: MarketData):
    A = M.asof
    pairs = ["EURSEK", "EURUSD", "USDSEK"]
    mid = {p: M.clean(M.s("fxfeed", "spot_snapshot", p, "mid")) for p in pairs}
    rows = [snap_row(p, mid[p], "fx", "fxfeed", asof=A, nd=4) for p in pairs]
    rows += [snap_row("ECB reference EURSEK", M.clean(M.s("ecb", "fx_reference", "SEK")), "fx", "ecb", asof=A, nd=4),
             snap_row("ECB reference EURUSD", M.clean(M.s("ecb", "fx_reference", "USD")), "fx", "ecb", asof=A, nd=4)]
    ch = [chart(f"fx-{p}", p, "Mid of the 15:00 Stockholm snapshot.", "fxfeed spot_snapshot", series_=[series(p, mid[p], j, 4)]) for j, p in enumerate(pairs)]
    ch.append(chart("fx-rv", "Realised vol", "21-day realised vol of daily log changes, annualised.", "fxfeed spot_snapshot", unit="%",
                    series_=[series(p, np.log(mid[p]).diff().rolling(21).std() * np.sqrt(252) * 100, j, 2) for j, p in enumerate(pairs)]))
    tri = (mid["USDSEK"] - mid["EURSEK"] / mid["EURUSD"]).dropna() * 1e4
    ch.append(chart("fx-tri", "USDSEK against the EUR cross", "Quoted USDSEK minus EURSEK ÷ EURUSD, in pips. Should sit near zero.",
                    "fxfeed spot_snapshot", unit=" pips", zero=True, series_=[series("Residual", tri, 0, 2)]))
    ecb = {"EURSEK": M.clean(M.s("ecb", "fx_reference", "SEK")), "EURUSD": M.clean(M.s("ecb", "fx_reference", "USD"))}
    ch.append(chart("fx-ecb", "Snapshot against the ECB fix", "15:00 Stockholm mid relative to the 14:15 CET ECB reference rate, in basis points.",
                    "fxfeed spot_snapshot, ecb fx_reference", unit=" bp", zero=True,
                    series_=[series(p, (1e4 * (mid[p] / ecb[p] - 1)).dropna(), j, 1) for j, p in enumerate(ecb)]))
    return rows, ch


def quality(M: MarketData):
    iss = M.issues
    months = pd.period_range(iss.date.min().to_period("M"), M.asof.to_period("M"), freq="M")
    tags = sorted(M.inventory.tag, key=lambda t: (section_of(t), t))
    cnt = iss.assign(m=iss.date.dt.to_period("M")).groupby(["dataset", "m"]).size()
    z = [[int(cnt.get((t, m), 0)) for m in months] for t in tags]
    heat = chart("dq-heat", "Issues by dataset and month", "Count of logged issues. Holiday republication counts once per day per closed market.",
                 "all datasets", kind="heat", unit=" issues", wide=True,
                 heat={"x": [m.strftime("%Y-%m") for m in months], "y": [t.replace("/", " ") for t in tags], "z": z}, height=620)
    kinds = ["Missing delivery", "Late correction", "Suspected outlier", "Stale print", "Holiday republication"]
    km = iss.assign(m=iss.date.dt.to_period("Q")).groupby(["kind", "m"]).size()
    q = pd.period_range(iss.date.min().to_period("Q"), M.asof.to_period("Q"), freq="Q")
    stack = chart("dq-kind", "Issues by kind per quarter", "Stacked count of logged issues.", "all datasets", kind="stack", unit="",
                  series_=[{"name": k, "slot": i, "x": [str(p) for p in q], "y": [int(km.get((k, p), 0)) for p in q]} for i, k in enumerate(kinds)], wide=True)
    return [heat, stack]


# ------------------------------------------------------------------ the monitor's view: sigma cells, level checks, flags
WINDOW = 250          # daily moves in the sigma estimate: about one year
ISSUE_DAYS = 30       # the issue window of the ops panel


def sigma_move(s: pd.Series, mode: str, scale: float = 1.0, window: int = WINDOW) -> dict:
    """Latest daily move of a series in sigma of its own past moves.

    mode "pct": move = percent change (what a desk quotes: "fell 3.32%"); "diff": move = scale * plain difference
    (scale 100 turns a rate in % into bp).
    sigma is the root-mean-square of the window moves before the latest one, so today's move does not dampen itself.
    A series that never moves (a policy rate between meetings) has sigma 0 and z 0.
    """
    s = s.dropna()
    mv = (100 * s.pct_change() if mode == "pct" else scale * s.diff()).dropna()
    move, past = float(mv.iloc[-1]), mv.iloc[-window - 1:-1].to_numpy()
    sd = float(np.sqrt(np.mean(past ** 2))) if len(past) else float("nan")
    z = move / sd if sd > 0 else 0.0
    prev, last = s.index[-2], s.index[-1]
    return {"value": float(s.iloc[-1]), "date": f"{last:%Y-%m-%d}", "prev": f"{prev:%Y-%m-%d}",
            "gap": int(np.busday_count(prev.date(), last.date())), "move": round(move, 4), "sd": round(sd, 4), "z": round(z, 2)}


def tint(z: float | None) -> str:
    """The sigma bucket a cell is tinted by: '' within 1 sigma (or no sigma), d1/d2/d3 for falls of 1-2, 2-3, 3+ sigma, u1/u2/u3 for rises."""
    if z is None or abs(z) < 1:
        return ""
    return ("d" if z < 0 else "u") + str(3 if abs(z) >= 3 else 2 if abs(z) >= 2 else 1)


def level_check(s: pd.Series, window: int = WINDOW) -> dict:
    """A level that should sit near zero (an FX cross gap), against its own past window observations: 5-95% band, range,
    and the share of past days smaller in size than today. Levels are not daily moves, so they get no sigma."""
    s = s.dropna()
    v, past = float(s.iloc[-1]), s.iloc[-window - 1:-1].to_numpy()
    p5, p95 = np.percentile(past, [5, 95])
    return {"value": round(v, 2), "date": f"{s.index[-1]:%Y-%m-%d}", "p5": round(float(p5), 2), "p95": round(float(p95), 2),
            "min": round(float(past.min()), 2), "max": round(float(past.max()), 2),
            "absPct": int(round(100 * float(np.mean(np.abs(past) < abs(v)))))}


def behind(date: str, asof: pd.Timestamp, lag: int) -> int:
    """Business days a value date trails the as-of day beyond the feed's normal publication lag."""
    return max(0, int(np.busday_count(pd.Timestamp(date).date(), asof.date())) - lag)


def _pts(ch: dict, name: str) -> pd.Series:
    s = next(x for x in ch["series"] if x["name"] == name)
    return pd.Series(s["y"], index=pd.to_datetime(s["x"]), dtype=float)


_STALE = re.compile(r"implied_vol (\S+) (\S+)% repeats (\S+)")


def cells(M: MarketData, charts: dict, bond_rows: list[dict]) -> tuple[list[dict], list[dict], dict]:
    """The 'What moved' grid: one cell per market with its latest move in sigma, the FX level checks, and the flags.

    Each cell names the chart series its history dialog draws (hist), so the dialog and the cell read the same numbers.
    Equities use the unrounded closes (the chart is rebased; factor scales it back to index points).
    """
    A = M.asof
    out = []

    def add(desk, key, name, short, mode, unit, cid, sname, lag=0, scale=1.0, s=None, **extra):
        src = s if s is not None else _pts(charts[cid], sname)
        c = {"desk": desk, "key": key, "name": name, "short": short, "mode": mode, "unit": unit, **sigma_move(src, mode, scale),
             "hist": {"id": cid, "s": sname}, "lag": lag, **extra}
        c["tint"] = tint(c["z"])
        out.append(c)

    for k, src in INDEX_SRC.items():
        close = M.clean(M.s(src, "index_close", k)).dropna()
        add("Equities", "eq" + k, INDEX_NAME[k], "OMXS30" if k == "OMXS30" else INDEX_NAME[k], "pct", "%", "eq-level", k, s=close,
            factor=float(close.iloc[0]) / 100)
    for k in INDEX_SRC:
        add("Vol", f"atm1m{k}", f"{k} 1M at-the-money vol", f"{k} 1M ATM", "diff", "vol pts", f"atmh-{k}", "1M")
        add("Vol", f"atm1y{k}", f"{k} 1Y at-the-money vol", f"{k} 1Y ATM", "diff", "vol pts", f"atmh-{k}", "1Y")
        add("Vol", f"skew{k}", f"{k} 3M skew, 90% minus 110%", f"{k} 3M skew", "diff", "vol pts", f"skew-{k}", "90 minus 110")
    for key, name, short, cid, sname, lag in (
            ("rb", "Riksbank policy rate", "Riksbank policy", "pol-SEK", "Riksbank policy rate", 0),
            ("swestr", "SWESTR", "SWESTR", "pol-SEK", "SWESTR", 1),
            ("ecb", "ECB deposit facility", "ECB deposit", "pol-EUR", "ECB deposit rate", 0),
            ("estr", "€STR", "€STR", "pol-EUR", "€STR", 1),
            ("fed", "Fed funds target, upper", "Fed funds upper", "pol-USD", "Target upper", 0),
            ("sofr", "SOFR", "SOFR", "pol-USD", "SOFR", 1),
            ("se10", "Sweden 10Y government yield", "Sweden 10Y", "govt10", "Sweden", 0),
            ("eu10", "Euro AAA 10Y spot yield", "Euro AAA 10Y", "govt10", "Euro AAA", 1),
            ("us10", "US Treasury 10Y yield", "UST 10Y", "govt10", "United States", 0)):
        add("Rates", key, name, short, "diff", "bp", cid, sname, lag, scale=100.0)
    for c in OIS:
        add("Rates", "slope" + c, f"{c} OIS 2s10s slope", f"{c} 2s10s", "diff", "bp", "slope", c, levelUnit="bp")
    add("Rates", "bSTI", "STIBOR 3M over OIS", "STIBOR − OIS", "diff", "bp", "basis", "STIBOR 3M", levelUnit="bp")
    add("Rates", "bEUR", "EURIBOR 6M over OIS", "EURIBOR − OIS", "diff", "bp", "basis", "EURIBOR 6M", levelUnit="bp")
    for b in bond_rows:
        if not b["live"]:
            continue
        group = "Sweden, SGB" if b["ccy"] == "SEK" else "Germany, DBR"
        add("Bonds", "b" + re.sub(r"\W", "", b["bond"]), f"{b['bond']}, {b['coupon']:g}% {b['maturity'][:4]}", re.sub(r"^DBR [\d.]+ ", "DBR ", b["bond"]), "diff", "pts",
            f"bonds-{b['ccy']}", b["bond"], group=group, ytm=b["ytm"], mat=b["maturity"])
    for p in ("EURSEK", "EURUSD", "USDSEK"):
        add("FX", "fx" + p, f"{p} spot", p, "pct", "%", f"fx-{p}", p)

    # flags: a value date later than the feed's usual lag, and stale vol prints on the as-of day
    flags = {}
    for c in out:
        n = behind(c["date"], A, c["lag"])
        if n:
            d = "a day" if n == 1 else f"{n} days"
            usual = f"it normally lags {c['lag']} business day" + ("s" if c["lag"] > 1 else "") if c["lag"] else "it is normally same-day"
            flags[c["key"]] = {"word": f"{n} day{'s' if n > 1 else ''} behind", "note": f"{c['short']} {d} behind",
                               "detail": f"{c['short']} value date is {pd.Timestamp(c['date']):%-d %b}; {usual}, so it is {d} later than usual."}
    iss = M.issues
    today = iss[(iss.date == A) & (iss.dataset == "volfeed/equity_vol_surface") & (iss.kind == "Stale print")]
    stale_by = {}
    for _, r in today.iterrows():
        m = _STALE.search(r.detail)
        if not m:
            continue
        tenor, strike, v = m.group(1), float(m.group(2)), float(m.group(3))
        k, atm = r.series, strike == 100.0
        stale_by[k] = stale_by.get(k, 0) + 1
        same = next((c for c in out if atm and c["key"] == f"atm{tenor.lower()}{k}"), None)
        detail = (f"The {tenor} {'at-the-money' if atm else f'{strike:g}% strike'} point repeats the previous day's {v:g}, "
                  "so its move is not real. Other points of the surface updated normally.")
        if same is not None:      # a stale point the grid shows anyway: flag that cell
            flags[same["key"]] = {"word": "stale", "note": "", "detail": detail}
            continue
        cell = {"desk": "Vol", "key": f"stale{k}{tenor}{strike:g}", "name": f"{k} {tenor} {'at-the-money' if atm else f'{strike:g}% strike'} vol",
                "short": f"{k} {tenor} {'ATM' if atm else f'{strike:g}%'}", "stale": True, "value": v, "date": f"{A:%Y-%m-%d}",
                "move": 0.0, "z": None, "tint": "", "unit": "vol pts", "ticker": k}
        flags[cell["key"]] = {"word": "stale", "note": "", "detail": detail}
        at = next(i for i, c in enumerate(out) if c["key"] == f"atm1m{k}")
        out.insert(at, cell)
    for k, n in stale_by.items():
        first = next(key for key, f in flags.items() if f["word"] == "stale" and k in key)
        flags[first]["note"] = f"{'one' if n == 1 else n} stale {k} vol print{'s' if n > 1 else ''}"

    checks = [{"key": "tri", "name": "USDSEK against the EUR cross", "short": "Cross gap", "unit": "pips",
               **level_check(_pts(charts["fx-tri"], "Residual")), "hist": {"id": "fx-tri", "s": "Residual"}}]
    for p, key in (("EURSEK", "ecbSEK"), ("EURUSD", "ecbUSD")):
        checks.append({"key": key, "name": f"{p} snapshot against the ECB fix", "short": f"{p} v ECB", "unit": "bp",
                       **level_check(_pts(charts["fx-ecb"], p)), "hist": {"id": "fx-ecb", "s": p}})
    return out, checks, flags


def _compact(ch: dict) -> dict:
    """A chart as the page draws it: time series carry x as day-number steps (the first is days since 1970), which
    roughly halves the payload; curves keep their tenor labels."""
    out = {k: ch.get(k) for k in ("id", "title", "sub", "kind", "unit", "group")}
    ser = []
    for s in ch["series"]:
        t = {k: s.get(k) for k in ("name", "slot", "shape", "dash")}
        if ch["kind"] == "time":
            d = pd.to_datetime(s["x"]).to_numpy().astype("datetime64[D]").astype(np.int64)
            t["dx"] = np.diff(d, prepend=0).tolist()
        else:
            t["x"] = s["x"]
            if s.get("text"):
                t["text"] = s["text"]
        t["y"] = s["y"]
        ser.append(t)
    out["series"] = ser
    return out


def payload(M: MarketData, generated: pd.Timestamp | None = None) -> dict:
    """Everything the page shows. Charts the page does not draw (heat maps, bar and stacked charts) are left out."""
    secs = {}
    for key, fn in (("rates", rates), ("bonds", bonds), ("equity", equity), ("vol", vol), ("fx", fx)):
        secs[key] = fn(M)
    charts = {c["id"]: c for _, ch in secs.values() for c in ch if c["kind"] in ("time", "curve")}
    grid, checks, flags = cells(M, charts, secs["bonds"][0])
    gen = generated if generated is not None else pd.Timestamp.now(tz="Europe/Stockholm")
    inv = M.inventory.copy()
    inv["first"] = inv["first"].dt.strftime("%Y-%m-%d")
    inv["last"] = inv["last"].dt.strftime("%Y-%m-%d")
    iss = M.issues[M.issues.date > M.asof - pd.Timedelta(days=ISSUE_DAYS)]
    iss = iss.assign(date=iss.date.dt.strftime("%Y-%m-%d"), section=iss.dataset.map(section_of))
    arr = [a.__dict__ for a in M.arrivals]
    for a in arr:
        a["publish"] = META[tuple(a["tag"].split("/"))].publish_time
        a["section"] = section_of(a["tag"])
    return {
        "asof": f"{M.asof:%Y-%m-%d}",
        "generated": f"{gen:%Y-%m-%d %H:%M}",
        "age": int(np.busday_count(M.asof.date(), gen.date())),
        "cells": grid, "checks": checks, "flags": flags,
        "arrivals": arr,
        "issues30": iss[["date", "dataset", "section", "kind", "series", "detail"]].values.tolist(),
        "recent": M.recent_issue_counts(ISSUE_DAYS),
        "inventory": json.loads(inv.to_json(orient="records")),
        "snap": {k: secs[k][0] for k in ("rates", "equity", "fx", "bonds")},
        "charts": {k: _compact(c) for k, c in charts.items()},
    }


def page(data: dict) -> str:
    """The HTML: template + shared randr.css + the page's own CSS + app.js, data inlined as JSON."""
    html = (HERE / "template.html").read_text()
    blob = json.dumps(data, separators=(",", ":"), allow_nan=False, ensure_ascii=False).replace("</", "<\\/").replace("<!--", "<\\!--")
    return (html.replace("/*__CSS__*/", style.css("randr") + (HERE / "style.css").read_text())
                .replace("/*__APP__*/", (HERE / "app.js").read_text())
                .replace('"__DATA__"', blob))


def build(root: Path, out: Path) -> dict:
    M = MarketData(root)
    data = payload(M)
    html = page(data)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    return {"bytes": len(html.encode()), "charts": len(data["charts"]), "issues": len(M.issues), "cells": len(data["cells"])}
