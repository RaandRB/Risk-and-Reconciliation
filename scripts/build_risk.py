"""Build reports/risk.html: the 1-day and 5-day expected shortfall of the book, where it sits, how it moves, and whether it can be trusted.

    uv run python scripts/build_risk.py               # reuses data/_cache/risk_figures.pkl when only text changed
    uv run python scripts/build_risk.py --recompute   # force figures() (reads the stored tables; the Scenarios build for the add-on takes about a minute)

The numbers come from data/derived (pnl, base, sens, backtest_factor, backtest_smoke), written by scripts/run_risk.py and scripts/build_backtest.py; this
script reads them, calls src/randr/risk for the measures and writes the page. Styles and shell: randr.dashboard.style (decision A8). Formulas are TeX (KaTeX).
"""
from __future__ import annotations

import hashlib
import html
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from build_curves_surfaces import svg_hist
from randr.book import load_book
from randr.canonical import derived
from randr.dashboard import style
from randr.market.snapshot import load_snapshot
from randr.risk import addon, backtest, contrib, measures, reval, sensitivities, taylor
from randr.scenarios.fhs import BLEND, LAM, LOOK, STRESS_W
from randr.scenarios.shock import HORIZONS, Scenarios

AS_OF = "2025-12-01"
OUT = Path("reports/risk.html")
WRITE = Path("reports/risk_writeup.html")
CACHE = Path("data/_cache/risk_figures.pkl")
TABLES = ("pnl", "base", "sens", "vol_checks", "backtest_factor", "backtest_smoke")
MINUS = "−"
MSEK = 1e6


# ------------------------------------------------------------------ figures
def _sens_tables():
    df = derived.read("sens")
    nv = df[df.kind == "node"].copy()
    nv[["uid", "tenor", "node"]] = nv.name.str.rsplit("|", n=2, expand=True)
    nv["tenor"], nv["node"], nv["vega"] = nv.tenor.astype(int), nv.node.astype(int), nv.delta
    return df, df[df.kind == "factor"].set_index(["name", "position"]), nv


def figures():
    """Everything the text quotes: per horizon the headline measures, the histogram, the Euler table and the Taylor columns; then sensitivities and the backtests."""
    book, snap = load_book(), load_snapshot(AS_OF)
    sens, fac, nv = _sens_tables()
    g = addon.node_g(nv, snap.vols)
    F, S = {}, {"h": {}}
    for h in HORIZONS:
        pnl, base, w, stress = reval.read(AS_OF, h)
        tot = pnl.sum(axis=1).to_numpy()
        hl, se = measures.headline(tot, w), measures.bootstrap_rel_se(tot, w)
        c = contrib.grouped(contrib.euler(pnl, w), book)
        sc = Scenarios(snap, h)
        ao = addon.addon(g, {u: pc.resid for u, pc in sc.vol.items()}, sc.days, h, w, ends=sc.ends)
        tay = {}
        for nm, m in (("fhs", sc.moves), ("plain", sc.plain_moves())):
            t = taylor.taylor_pnl(fac, m, sc.factors, pnl.columns).sum(axis=1).to_numpy()
            tay[nm] = dict(es975=measures.var_es(t, w, 0.025)[1], var99=measures.var_es(t, w, 0.01)[0], es99=measures.var_es(t, w, 0.01)[1])
        cnt, edges = np.histogram(tot / MSEK, bins=40, weights=w / w.sum() * 100)          # the dashboard draws this itself (randr.css tokens)
        F[f"hist{h}"] = svg_hist(tot / MSEK, w, [(-hl["es975"] / MSEK, "ES97.5", 3, "end"), (-hl["var99"] / MSEK, "VaR99", 1, "start")], label=f"{h}-day P&L distribution")
        S["h"][h] = dict(hist=(edges, cnt), hl=hl, se=se, addon=ao, tay=tay, nav=float(base.sum()), n=len(tot), stress=float(w[stress].sum()), worst=float(tot.min()), best=float(tot.max()),
                         contrib=c.assign(share=c.contrib / c.contrib.sum()), by_type=contrib.by(c, "type"), by_ccy=contrib.by(c, "ccy"), es_sum=float(c.contrib.sum()))
    S["nav"] = S["h"][HORIZONS[0]]["nav"]
    par = sens[sens.kind == "dv01"]
    S["dv01"] = par[par.name.str.endswith("|parallel")].groupby("name").delta.sum().rename(lambda n: n.split("|")[1])
    spot = fac.reset_index()
    spot = spot[spot.name.str.startswith("spot|")]
    S["spot_delta"] = spot.groupby("name").delta.sum().rename(lambda n: n.split("|")[1]) * 0.01        # SEK per 1% move
    S["buckets"] = sensitivities.buckets(nv)
    S["corr_delta"] = float(sens[sens.kind == "corr"].delta.sum())
    S["n_factors"] = int(sens[sens.kind == "factor"].name.nunique())
    fb = derived.read("backtest_factor")
    ft = backtest.factor_table(fb)
    ft["group"] = ft.index.str.split("|").str[0]
    ft["pmin"] = ft[["p_lo", "p_hi"]].min(axis=1)
    S["bt_factor"] = dict(days=int(fb.date.nunique()), n=len(ft), lo=int((ft.p_lo < 0.05).sum()), hi=int((ft.p_hi < 0.05).sum()),
                          lo_few=int(((ft.p_lo < 0.05) & (ft.hits_lo < ft.exp_lo)).sum()), hi_few=int(((ft.p_hi < 0.05) & (ft.hits_hi < ft.exp_hi)).sum()),
                          by_group=ft.groupby("group").agg(n=("n", "size"), lo=("p_lo", lambda p: int((p < 0.05).sum())), hi=("p_hi", lambda p: int((p < 0.05).sum()))),
                          worst=ft.sort_values("pmin").head(6)[["n", "hits_lo", "exp_lo", "p_lo", "hits_hi", "exp_hi", "p_hi"]])
    sm = derived.read("backtest_smoke")
    S["bt_smoke"] = dict(days=len(sm), n_scen=int(sm.n_scen.iloc[0]), first=sm.date.min(), last=sm.date.max(), summary=backtest.summary(sm, "real_f", "_f", backtest.SMOKE_LEVELS),
                         proxy=backtest.summary(sm, "real_p", "_p", backtest.SMOKE_LEVELS), mean_es90=float(sm.es90_f.mean()), mean_real=float(sm.real_f.abs().mean()))
    return F, S


# ------------------------------------------------------------------ content
n0 = lambda v: f"{v:,.0f}".replace("-", MINUS)
pc = lambda v, d=1: "0%" if round(v * 100, d) == 0 else f"{v * 100:.{d}f}%".replace("-", MINUS)
T = lambda s: html.escape(s, quote=False)


def v2_items():
    """The V2 list in README.md, the one place it is written: {id: text}."""
    import re
    txt = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8").split("\n## V2\n", 1)[1].split("\n## ", 1)[0]
    return {m[0]: html.escape(m[1]) for m in re.findall(r"^- \[[ xX]\] (V2\.\d+) (.*)$", txt, flags=re.M)}


REFS = ["Artzner, Delbaen, Eber, Heath (1999), Coherent measures of risk, Mathematical Finance 9.",
        "Acerbi, Tasche (2002), On the coherence of expected shortfall, Journal of Banking and Finance 26.",
        "Basel Committee (2019), Minimum capital requirements for market risk (the 97.5% expected shortfall).",
        "Barone-Adesi, Giannopoulos, Vosper (1999), VaR without correlations for portfolios of derivative securities, Journal of Futures Markets 19.",
        "Kupiec (1995), Techniques for verifying the accuracy of risk measurement models, Journal of Derivatives 3.",
        "Christoffersen (1998), Evaluating interval forecasts, International Economic Review 39.",
        "Acerbi, Szekely (2014), Back-testing expected shortfall, Risk, December."]


def story(F, S):
    """Nine sections, each in the lecturer register: the question, the idea, the equation, today's value and what it means, and why this method."""
    eq = lambda t: f'<div class="eq">\\[{T(t)}\\]</div>'
    P = lambda t: f"<p>{t}</p>"
    figs = lambda *xs: f'<div class="figs">{"".join(xs)}</div>'
    steps = lambda *rows: '<dl class="steps">' + "".join(f"<dt>{a}</dt><dd>{b}</dd>" for a, b in rows) + "</dl>"
    h1, h5 = S["h"][1], S["h"][5]
    nav = S["nav"]
    out = {}

    def table(head, rows, cls="glance"):
        th = "".join(f'<th scope="col">{h}</th>' for h in head)
        tr = "".join('<tr><th scope="row">' + r[0] + "</th>" + "".join(f"<td>{c}</td>" for c in r[1:]) + "</tr>" for r in rows)
        return f'<table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>'

    def fig(key, cap, take=""):
        tk = f'<p class="take">{take}</p>' if take else ""
        return f'<figure class="fig"><figcaption><span>{cap}</span></figcaption>{F[key]}{tk}</figure>'

    rows = []
    for h, d in S["h"].items():
        hl = d["hl"]
        rows.append((f"{h} day", n0(hl["es975"]), n0(hl["var99"]), n0(hl["es99"]), n0(d["addon"]), f'<b>{n0(hl["es975"] + d["addon"])}</b>', pc((hl["es975"] + d["addon"]) / nav, 2)))
    out["glance"] = (
        P(f"The question a risk manager asks of a book is how much it can lose on a bad day. For the multi-asset book of {AS_OF} (net asset value {n0(nav)} SEK) the answer is below: the <b>97.5% expected shortfall</b> (ES97.5) of the P&amp;L, "
          f"the <b>99% value at risk</b> (VaR99) beside it, and the <b>vol residual add-on</b> that the ES leaves out. The headline charge is ES97.5 plus the add-on (decisions R3 and S2). Losses are positive, in SEK.")
        + table(["Horizon", "ES97.5", "VaR99", "ES99", "Add-on", "ES97.5 + add-on", "% of NAV"], rows)
        + P(f"Both horizons come from the same machinery: {h1['n']:,} historical scenarios, every position revalued in full in each (decision R9). The 5-day number is a risk figure only, with no 5-day backtest: overlapping windows give dependent exceptions.")
        + figs(fig("hist1", "1-day P&amp;L across the scenarios, MSEK", f"Bars are scenario weights. The worst scenario loses {n0(-h1['worst'])} SEK."),
               fig("hist5", "5-day P&amp;L, MSEK", f"The worst of the {h5['n']:,} scenarios loses {n0(-h5['worst'])} SEK."))
        + P('The sections take each number in turn. The curves, forwards, surfaces and the scenarios themselves are on <a href="curves_and_surfaces.html">the curves and surfaces page</a>.'))

    tf, tp = h1["tay"]["fhs"], h1["tay"]["plain"]
    out["dist"] = steps(
        ("Question", "What would the book be worth in each market state that history says is possible tomorrow, and how likely is each?"),
        ("Idea", f"A scenario is one historical day of factor changes (rate quotes, spot, dividends, FX, Z-spreads, the vol surface's principal-component scores), rescaled to today's volatility by an EWMA filter with decay {LAM} "
                 "(filtered historical simulation [4]). The factors that moved together that day move together. The scenario is added to today's quotes, the market is rebuilt (curves refitted, vol grid repaired and refitted, local vol and SLV recalibrated) "
                 "and every position is priced again by its own pricer. The P&amp;L of a position is the new value minus today's."),
        ("Equation", eq(r"\text{P\&L}_i = \sum_p \Big[ V_p\big(\Phi(x_0 \oplus \Delta x_i)\big) - V_p\big(\Phi(x_0)\big) \Big]")
                     + P(rf"\(\Phi\) is the market object built from quotes, \(x_0\) today's quotes, \(\Delta x_i\) scenario i's change, \(V_p\) the pricer of position p. Weights: the last {LOOK} filtered days share {pc(1 - BLEND, 0)}, "
                         rf"the {STRESS_W} days of the SX5E's most turbulent stretch share the other \(\beta = {pc(BLEND, 0)}\) (decision R1).")),
        ("Today", f"{h1['n']:,} one-day scenarios, stress weight {pc(h1['stress'], 1)}. They run from a loss of {n0(-h1['worst'])} SEK to a gain of {n0(h1['best'])} SEK."),
        ("Why this method",
         P(f"The obvious alternative is a second-order (delta-gamma) approximation: bump each factor once and multiply by the scenario's move. It is far cheaper. On the same scenarios it gives ES97.5 of <b>{n0(tf['es975'])}</b> SEK "
           f"against the full revaluation's <b>{n0(h1['hl']['es975'])}</b> ({(tf['es975'] / h1['hl']['es975'] - 1) * 100:+.0f}%): the book is not linear in the vol scores, and the barrier and variance swap are not linear in anything. "
           f"Taylor is a comparison column, not the number. On unfiltered moves (plain historical simulation) the same Taylor gives {n0(tp['es975'])}; a full plain revaluation is V2.14.")))

    out["measures"] = steps(
        ("Question", "One scenario is not a risk number. Which single number summarises the bad tail, and how far can it be trusted?"),
        ("Idea", "Order the scenarios by P&amp;L. VaR at level a is the loss at the a-quantile. Expected shortfall (ES) is the weighted mean loss over the worst share a, so it also says how bad the bad days are [1, 2]. "
                 "The scenario that straddles the tail's edge counts for the part of its weight that fits, which makes ES linear in the P&amp;L and the contributions below exact."),
        ("Equation", eq(r"\mathrm{VaR}_a = -Q_a(\text{P\&L}), \qquad \mathrm{ES}_a = -\frac{1}{a}\sum_i \tau_i\,\text{P\&L}_i")
                     + P(r"\(\tau_i\) is the weight scenario i has inside the worst-a tail; the \(\tau_i\) sum to a.")),
        ("Today", f"One day: ES97.5 {n0(h1['hl']['es975'])}, VaR99 {n0(h1['hl']['var99'])}, ES99 {n0(h1['hl']['es99'])} SEK; ES97.5 is {h1['hl']['ratio']:.2f} times ES99. At five days: {n0(h5['hl']['es975'])}, {n0(h5['hl']['var99'])}, {n0(h5['hl']['es99'])}; "
                  rf"VaR99 is {h5['hl']['var99'] / h1['hl']['var99']:.2f} times its one-day value, a little under \(\sqrt5 = 2.24\)."),
        ("Why ES97.5",
         P("For a normal distribution ES97.5 and VaR99 are the same depth (2.34 and 2.33 standard deviations), so the headline keeps the old depth while averaging about thirty scenarios instead of a dozen (decision R3). The Basel market-risk framework chose the same [3]. "
           "Steadiness is measured: redraw the scenarios with replacement 400 times, recompute, and take standard deviation over mean.")
         + table(["", "VaR99", "ES97.5", "ES99"], [(f"{h} day", *(pc(S['h'][h]['se'][k], 1) for k in ("var99", "es975", "es99"))) for h in HORIZONS])
         + P("ES97.5 is steadier than ES99 at both horizons, which is what R3 asked of it. It is not steadier than VaR99 on this book. VaR99 stays on the page because it is what the backtest tests.")))

    bt, bc = h1["by_type"], h1["by_ccy"]
    cc = h1["contrib"].sort_values("contrib", ascending=False)
    out["contrib"] = steps(
        ("Question", "ES97.5 is one number for the book. Which positions put it there, and which take it down?"),
        ("Idea", "Total P&amp;L is the sum of the positions' P&amp;L, and ES is a weighted mean of it over the tail, so each position's own weighted mean over the same tail is its Euler contribution and the contributions add to ES exactly. A negative contribution is a hedge."),
        ("Equation", eq(r"\mathrm{ES}_a = \sum_p \mathrm{ES}_{a,p}, \qquad \mathrm{ES}_{a,p} = -\frac{1}{a}\sum_i \tau_i\,\text{P\&L}_{i,p}")),
        ("Today", f"The contributions sum to {n0(h1['es_sum'])} SEK, the one-day ES97.5. By type: " + ", ".join(f"{k.lower()} {n0(v)}" for k, v in bt.sort_values(ascending=False).items() if abs(v) > 0.5)
                  + ". By currency: " + ", ".join(f"{k} {n0(v)}" for k, v in bc.sort_values(ascending=False).items() if abs(v) > 0.5) + "."),
        ("Why Euler from ES", "Contributions from VaR are the positions' P&amp;L in the one scenario at the quantile; they are additive but rest on a single scenario, so the top position changes day to day. The tail mean uses about thirty (R3)."),
    ) + table(["Position", "Type", "Ccy", "Contribution, SEK", "Share of ES"], [(f"<code>{i}</code>", r.type, r.ccy, n0(r.contrib), pc(r.share, 0)) for i, r in cc.iterrows() if abs(r.contrib) > 0.5])

    bk = S["buckets"]
    brow = [(("1M", "3M", "6M", "1Y", "2Y")[k], *(n0(v) for v in r)) for k, (_, r) in enumerate(bk.iterrows())]
    out["sens"] = steps(
        ("Question", "If one market quote moves a little, how much does the book move? This is what a hedger trades against, and the first-order check on the revaluation."),
        ("Idea", "A sensitivity is a bump and a rebuild: move one quote of the snapshot, build the market by the same function the scenarios use, reprice, take the central difference. There is no second path that could drift from the scenarios. "
                 "A key-rate DV01 is the delta of one par quote; the parallel DV01 bumps a whole curve."),
        ("Equation", eq(r"\Delta_f = \frac{V(x + h e_f) - V(x - h e_f)}{2h}, \qquad \Gamma_f = \frac{V(x + h e_f) - 2V(x) + V(x - h e_f)}{h^2}")
                     + P(r"Common random numbers on both sides keep Monte Carlo noise out. \(h\) is 0.01 bp for DV01 (monotone convex has kinks that make 1 bp not linear), 1% for spot, FX and dividends, half a vol point for a vol node.")),
        ("Today", f"{S['n_factors']} factors carry a sensitivity. Parallel DV01, SEK per bp: " + ", ".join(f"{k} {n0(v)}" for k, v in S["dv01"].items()) + ". Spot delta, SEK per 1% move: "
                  + ", ".join(f"{k.replace('INDEX.', '')} {n0(v)}" for k, v in S["spot_delta"].items()) + f". Basket correlation (all pairs +0.01): {n0(S['corr_delta'] * 0.01)} SEK."),
        ("Vega", P("Bumped node by node on each index's 5 by 25 vol grid and summed into buckets by expiry and strike (R11), SEK per vol point.") + table(["Expiry", "Wing −", "Put side", "ATM", "Call side", "Wing +"], brow)),
        ("Why bump", "Analytic Greeks exist for the vanilla and the swap, not for a barrier priced on a calibrated SLV. Bumping gives one definition for every position through the code path that prices a scenario. Vol-of-vol is held fixed (M2; V2.8)."))

    out["addon"] = steps(
        ("Question", "The scenarios move the vol surface through a few principal components. What does the book lose to the part of the surface they do not move?"),
        ("Idea", "Each index's grid has 125 nodes and the scenarios carry its moves through scores that explain 95% of the daily variance. The remainder is the residual. It is not in the scenario P&amp;L, so it is charged through the nodes' vegas."),
        ("Equation", eq(r"g_n = \frac{\mathrm{vega}_n}{0.01}\,\frac{\sigma_n}{2}, \qquad \text{add-on} = \mathrm{ES}_{97.5}\Big(\sum_{n} g_n\,\varepsilon_{n,i}\Big)")
                     + P(r"\(\varepsilon_{n,i}\) is the residual change of \(\ln w\) at node n over scenario i's days; \(d\ln w = 2\,d\sigma/\sigma\) turns SEK per vol point into SEK per unit of \(\ln w\). The add-on is added to ES, not netted against it.")),
        ("Today", f"{n0(h1['addon'])} SEK at one day ({pc(h1['addon'] / h1['hl']['es975'], 0)} of ES97.5), {n0(h5['addon'])} at five days."),
        ("Why this form", "Giving every node its own scenario factor would multiply the scenario count. Charging the residual through the vegas keeps it fixed. The other add-ons (a fit-error charge, a minimum for far out-of-the-money shorts) are V2.6."))

    bf, bs = S["bt_factor"], S["bt_smoke"]
    sm = bs["summary"]
    srow = [(f"VaR{t}", f"{sm[t]['kupiec']['x']} of {sm[t]['kupiec']['n']}", f"{sm[t]['kupiec']['expected'] * sm[t]['kupiec']['n']:.1f}", f"{sm[t]['kupiec']['pvalue']:.2f}",
             f"{sm[t]['christoffersen']['pvalue']:.2f}", f"{sm[t]['cc']['pvalue']:.2f}") for t in ("95", "90")]
    grow = [(g, int(r.n), int(r.lo), int(r.hi), f"{0.05 * r.n:.1f}") for g, r in bf["by_group"].iterrows()]
    out["backtest"] = steps(
        ("Question", "Is the number right? Too small is dangerous; too large costs capital for nothing."),
        ("Idea", "Forecast on each day, wait a day, compare. An exception is a day the loss exceeds the VaR. Kupiec tests the rate [5], Christoffersen the clustering [6], Acerbi and Szekely the size of the losses on exception days, which is what an ES promises [7]. "
                 "The expected rate is not the nominal one: the stress block adds scenarios calm days do not draw from, so the model's own exception rate on a calm day is lower. Kupiec is read against that rate."),
        ("Equation", eq(r"\mathrm{LR}_{\text{uc}} = -2\ln\frac{(1-p)^{n-x}p^{x}}{(1-\hat p)^{n-x}\hat p^{x}} \sim \chi^2_1, \qquad Z_2 = \frac{1}{N a}\sum_t \frac{X_t\,\mathbf 1[X_t \le -\mathrm{VaR}_t]}{\mathrm{ES}_t} + 1")
                     + P(r"x exceptions in n days, expected rate p, \(\hat p = x/n\); \(X_t\) the realised P&amp;L. \(Z_2\) is zero when the tail is right and negative when exception losses exceed the forecast.")),
        ("Evidence 1: every factor",
         P(f"Over {bf['days']} days the risk factors can be backtested without pricing: each factor's realised next-day move against the 1% and 99% quantiles of its scenario moves. Of {bf['n']} factors, {bf['lo']} fall below and {bf['hi']} above the 5% Kupiec line, "
           f"where about {0.05 * bf['n']:.0f} of each would be expected from chance. Of those, {bf['lo_few']} below and {bf['hi_few']} above have <i>fewer</i> exceptions than the model expects, which means a tail wider than the days drew (conservative), not too narrow. Only the rest are tails that are too thin. Factors whose dividend year has passed are left out, and a realised move that ties the quantile is not an exception. Days are not independent draws, so read it as a ranking of where to look.")
         + table(["Factor kind", "Factors", "Failing, low tail", "Failing, high tail", "Expected by chance"], grow)),
        ("Evidence 2: the book, reduced",
         P(f"<b>This is a smoke test, not a test of the model.</b> The full book backtest prices every day's scenarios and was measured at about 10.6 days of compute, so it is deferred (V2.16). What ran: {bs['n_scen']} seeded scenarios a day on the last {bs['days']} window days "
           f"({bs['first']:%d %b} to {bs['last']:%d %b %Y}), forecast at VaR95 and ES90 so that {bs['n_scen']} scenarios still put several in the tail. {bs['days']} days cannot show a rate: one exception more or less moves it by {100 / bs['days']:.0f} points.")
         + table(["", "Exceptions", "Expected", "Kupiec p", "Christoffersen p", "Joint p"], srow)
         + P(f"Acerbi-Szekely at ES90: {sm['as90']:+.2f}" + (", its value when no day is an exception, and Christoffersen has no clusters to test, so neither says anything yet. " if sm["90"]["kupiec"]["x"] == 0 else ". ") + "What the run shows is that the chain works end to end on the held book: forecast on a day, price the next day the same way, compare.")),
        ("Why this design", "The P&amp;L of the held book, priced the same way on both days, is the test that matters. The per-factor test is cheap and says where in the scenario set a failure would come from."))

    v2 = v2_items()
    out["v2"] = P("Described here but not built, with the id on the README list:") + "<ul>" + "".join(f"<li><b>{k}</b> {v2[k]}</li>" for k in ("V2.5", "V2.6", "V2.8", "V2.10", "V2.14", "V2.16") if k in v2) + "</ul>"
    out["choices"] = (
        "<ul><li><b>Headline.</b> ES97.5 with VaR99 beside it, against VaR99 or ES99 alone (R3).</li>"
        "<li><b>One lookback.</b> Every factor uses the same filtered days and stress block (R1): correlation comes from sharing days.</li>"
        "<li><b>Full revaluation</b> in every scenario (R7), against delta-gamma: the Taylor column shows what skipping it costs.</li>"
        "<li><b>Horizons.</b> One day, backtested; five days, a risk figure by block FHS (R9).</li>"
        "<li><b>Backtest.</b> Kupiec, Christoffersen and Acerbi-Szekely against the stress-adjusted rate (R4).</li></ul>"
        '<h3 class="refs-h">References</h3><ol class="refs">' + "".join(f'<li id="r{i}">{html.escape(r)}</li>' for i, r in enumerate(REFS, 1)) + "</ol>")
    return out


TITLES = [("glance", "At a glance"), ("dist", "The P&amp;L distribution"), ("measures", "ES and VaR"), ("contrib", "Where the risk sits"), ("sens", "Sensitivities"),
          ("addon", "The vol residual add-on"), ("backtest", "Is the number right?"), ("v2", "Not built yet: the V2 list"), ("choices", "Choices and references")]


def writeup(F, S):
    """reports/risk_writeup.html: the step-by-step explainer, in the write-up style. The dashboard links each panel to a section of it."""
    body = story(F, S)
    nav = "".join(f'<a href="#{k}">{t}</a>' for k, t in TITLES)
    secs = "".join(f'<section id="{k}"><h2>{t}</h2>{body[k]}</section>' for k, t in TITLES)
    lede = f"How the one-day and five-day expected shortfall of the book on {AS_OF} is computed, where it sits, how it moves, and the evidence on whether it can be trusted."
    foot = ('<p>Back to <a href="risk.html">the risk dashboard</a>. Generated by <code>scripts/build_risk.py</code> from <code>data/derived</code>. Companion pages: <a href="curves_and_surfaces.html">curves and surfaces</a>, '
            '<a href="book.html">the book</a>, <a href="how_it_works.html">how the synthetic market works</a>. Open choices: <a href="/#decisions">decisions board</a>.</p>')
    return style.shell("Risk: how it is computed", lede, nav, secs, foot, styles=("writeup", "curves"))


# ------------------------------------------------------------------ dashboard (docs/style.md)
WRITEUP = "risk_writeup.html"
DESKS = {"INDEX": "Equity", "BASKET": "Equity", "BOND": "Rates and bonds", "IRS": "Rates and bonds", "OPT": "Options and vol", "BARRIER": "Options and vol",
         "VARSWAP": "Options and vol", "VOLSWAP": "Options and vol"}
SHARE_STEPS = (0.05, 0.15, 0.30)             # a position's share of ES: the tint steps of the legend (like 1σ, 2σ, 3σ)
mm = lambda v, d=2: f"{v / MSEK:.{d}f}".replace("-", MINUS)
kk = lambda v: f"{v / 1e3:,.0f}k".replace("-", MINUS) if abs(v) >= 500 else "0"
how = lambda sec, label="How this is computed": f'<a class="more" href="{WRITEUP}#{sec}">{label}</a>'


def tint(share: float) -> str:
    """The cell class of a position's share of ES: u1..u3 (orange) where it adds risk, d1..d3 (blue) where it hedges, none under the first step."""
    n = sum(abs(share) >= s for s in SHARE_STEPS)
    return "" if n == 0 else ("u" if share > 0 else "d") + str(n)


def _ticks(lo, hi, n=5):
    raw = (hi - lo) / n
    mag = 10 ** np.floor(np.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    return [float(t) for t in np.arange(np.ceil(lo / step) * step, hi + 1e-9, step)]


def svg_dist(edges, cnt, marks, label, w=640, h=230):
    """Weighted P&L histogram as inline SVG in the page's tokens. marks: (x, text, css class, anchor); x in MSEK."""
    L, R, Tp, B = 40, 10, 24, 24
    hi = max(cnt.max(), 1e-9) * 1.08
    x0, x1 = edges[0], edges[-1]
    px = lambda v: L + (v - x0) / (x1 - x0) * (w - L - R)
    py = lambda v: Tp + (hi - v) / hi * (h - Tp - B)
    o = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{html.escape(label)}">']
    for t in _ticks(0, hi, 4):
        o.append(f'<g class="grid"><line x1="{L}" x2="{w - R}" y1="{py(t):.1f}" y2="{py(t):.1f}"/></g><text class="tick" x="{L - 6}" y="{py(t) + 3.5:.1f}" text-anchor="end">{t:g}%</text>')
    for c, a, b in zip(cnt, edges[:-1], edges[1:]):
        o.append(f'<rect class="bar" x="{px(a) + 0.5:.1f}" y="{py(c):.1f}" width="{max(px(b) - px(a) - 1, 0.5):.1f}" height="{py(0) - py(c):.1f}"/>')
    for t in _ticks(x0, x1, 6):
        o.append(f'<text class="tick" x="{px(t):.1f}" y="{h - 6}" text-anchor="middle">{t:g}</text>')
    for xv, name, cls, anchor in marks:
        o.append(f'<line class="mk {cls}" x1="{px(xv):.1f}" x2="{px(xv):.1f}" y1="{Tp - 4}" y2="{py(0):.1f}"/>'
                 f'<text class="lab" x="{px(xv) + (4 if anchor == "start" else -4):.1f}" y="{Tp - 8}" text-anchor="{anchor}">{html.escape(name)}</text>')
    o.append("</svg>")
    return "".join(o)


def hbars(title, s: pd.Series):
    """Contribution bars from a common zero: orange where a group adds to ES, blue where it hedges."""
    s = s[s.abs() > 0.5].sort_values(ascending=False)
    lo, hi = min(0.0, s.min()), max(0.0, s.max())
    rows = "".join(f'<div class="hbar"><span>{T(str(k))}</span><span class="track"><span class="fill{" neg" if v < 0 else ""}" style="left:{(min(0, v) - lo) / (hi - lo) * 100:.1f}%;width:{abs(v) / (hi - lo) * 100:.1f}%"></span></span>'
                   f'<span class="v">{kk(v)}</span></div>' for k, v in s.items())
    return f'<h3>{title}</h3><div class="hbars">{rows}</div>'


def pos_stats(h=1, root=derived.ROOT):
    """Per position from the stored P&L matrix of horizon h: value, weighted sd of scenario P&L, its share of the book's sd (Euler: cov with the total over the total's variance, sums to 1), weighted mean and worst scenario P&L, in SEK."""
    pnl, base, w, _ = reval.read(AS_OF, h, root=root)
    wn = (w / w.sum())[:, None]
    x = pnl.to_numpy()
    mean = (x * wn).sum(axis=0)
    dev = x - mean
    tot = dev.sum(axis=1, keepdims=True)
    var = float((tot * tot * wn).sum())
    cov = (dev * tot * wn).sum(axis=0)
    sd = np.sqrt((dev ** 2 * wn).sum(axis=0))
    return pd.DataFrame(dict(value=base.reindex(pnl.columns).to_numpy(), vol=sd, vshare=cov / var if var > 0 else 0.0 * cov, mean=mean, worst=x.min(axis=0)), index=pnl.columns)


def _bar(v, lo, hi, text, sub="", pnl=False):
    """A table cell with a bar from a common zero (orange adds risk, blue hedges; for a P&L a loss is orange) and the number beside it; data-v is the sort key."""
    span = (hi - lo) or 1.0
    return (f'<td class="n bc" data-v="{v:.6g}"><span class="b"><i class="{"neg" if (v > 0 if pnl else v < 0) else ""}" style="left:{(min(0, v) - lo) / span * 100:.1f}%;width:{abs(v) / span * 100:.1f}%"></i></span>'
            f'<span class="t">{text}<small>{sub}</small></span></td>')


def pos_table(c, ps, h):
    """One horizon of the position comparison, sortable, every measure a bar: share of ES, share of vol, mean and worst scenario P&L (SEK; a % of value only where the value is large enough to mean something)."""
    ids = list(c.sort_values("contrib", ascending=False).index)
    cols = dict(es=c.share[ids], vs=ps.vshare[ids], mean=ps["mean"][ids], worst=ps.worst[ids])
    rg = {k: (min(0.0, v.min()), max(0.0, v.max())) for k, v in cols.items()}
    big = 0.002 * ps.value.abs().sum()
    def row(i):
        p = ps.loc[i]
        pct = f" ({pc(p.worst / p.value, 1)})" if abs(p.value) >= big else ""
        return (f'<tr><th scope="row">{T(i)}<span class="ty"> {c.type[i].lower()}</span></th><td class="n" data-v="{p.value:.6g}">{kk(p.value)}</td>'
                + _bar(c.share[i], *rg["es"], pc(c.share[i], 0), kk(c.contrib[i])) + _bar(p.vshare, *rg["vs"], pc(p.vshare, 0), kk(p.vol))
                + _bar(p["mean"], *rg["mean"], kk(p["mean"]), pnl=True) + _bar(p.worst, *rg["worst"], kk(p.worst), pct, pnl=True) + "</tr>")
    heads = ("Value, SEK", "Share of ES (SEK)", "Share of vol (sd, SEK)", "Mean P&amp;L, SEK", "Worst scenario, SEK")
    th = "".join(f'<th class="n" data-k="{k}" scope="col" aria-sort="none">{t}</th>' for k, t in enumerate(heads))
    return (f'<div class="tbl-wrap hz" data-h="{h}"{"" if h == 1 else " hidden"}><table class="pos"><thead><tr><th scope="col">Position</th>{th}</tr></thead>'
            f'<tbody>{"".join(row(i) for i in ids)}</tbody></table></div>')


def pos_section(c1, c5, ps):
    seg = '<span class="seg" role="group" aria-label="Horizon"><button type="button" data-h="1" aria-pressed="true">1 day</button><button type="button" data-h="5" aria-pressed="false">5 days</button></span>'
    return (f'<section class="sec" aria-labelledby="p-h"><div class="sec-h"><h2 id="p-h">Position numbers</h2><p class="cap">Share of ES, share of volatility, mean and worst scenario P&amp;L per position; click a heading to sort.</p></div>'
            f'<div class="panel"><h2>{seg}</h2>{pos_table(c1, ps[1], 1)}{pos_table(c5, ps[5], 5)}</div></section>')


def dash(F, S, ps=None):
    """reports/risk.html: the risk dashboard. First screen: the verdict and the stats row; below it the position grid, the distribution, contributions, sensitivities, the backtest."""
    ps = {h: pos_stats(h) for h in (1, 5)} if ps is None else ps
    h1, h5 = S["h"][1], S["h"][5]
    nav, e1, e5 = S["nav"], h1["hl"], h5["hl"]
    c1, c5 = h1["contrib"], h5["contrib"]
    top = c1.contrib.idxmax()
    sm, bf, bs = S["bt_smoke"]["summary"], S["bt_factor"], S["bt_smoke"]
    k95 = sm["95"]["kupiec"]
    verdict = (f"A bad day costs the book about {mm(e1['es975'])} MSEK ({pc(e1['es975'] / nav, 2)} of NAV) on average over the worst 2.5% of days; "
               f"on 1 in 100 days it loses at least {mm(e1['var99'])} MSEK, and {pc(c1.share[top], 0)} of the ES comes from {T(top)}.")
    stat = lambda l, v, q="": f'<div class="stat"><div class="l">{l}</div><div class="v">{v}</div><div class="l">{q}</div></div>'
    stats = "".join([
        stat("1-day ES97.5", f"{mm(e1['es975'])}<small>MSEK</small>", f"+ add-on {mm(h1['addon'])}"), stat("1-day VaR99", f"{mm(e1['var99'])}<small>MSEK</small>", f"{pc(e1['var99'] / nav, 2)} of NAV"),
        stat("5-day ES97.5", f"{mm(e5['es975'])}<small>MSEK</small>", f"+ add-on {mm(h5['addon'])}"), stat("5-day VaR99", f"{mm(e5['var99'])}<small>MSEK</small>", "risk figure, no 5-day backtest"),
        stat("Base NAV", f"{nav / MSEK:.1f}<small>MSEK</small>", f"book of {AS_OF}"),
        stat("Backtest", "Smoke run only", f"{bs['days']} days, {k95['x']} exceptions, {k95['expected'] * k95['n']:.1f} expected; full run V2.16")])

    # the grid: positions by desk, tinted by their share of the 1-day ES
    desks: dict[str, list] = {}
    for pid, r in c1.iterrows():
        desks.setdefault(DESKS.get(r.type, r.type.title()), []).append(pid)
    cells = ""
    for d, ids in desks.items():
        tot = c1.contrib[ids].sum()
        cs = "".join(f'<button type="button" class="cell {tint(c1.share[i])}" data-n="{T(i)}" data-t="{r_t.lower()}" data-c="{c1.ccy[i]}" data-c1="{mm(c1.contrib[i], 3)}" data-s1="{pc(c1.share[i], 0)}" '
                     f'data-c5="{mm(c5.contrib[i], 3)}" data-s5="{pc(c5.share[i], 0)}"><span class="nm">{T(i)}</span><span class="mv num">{kk(c1.contrib[i])}</span><span class="sg num">{pc(c1.share[i], 0)}</span></button>'
                     for i in ids for r_t in [c1.type[i]])
        cells += f'<div class="desk"><h3>{d}<span>{kk(tot)} SEK</span></h3><div class="cells">{cs}</div></div>'
    sw = lambda c: f'<i class="sw" style="background:var(--{c})"></i>'
    legend = (f'<div class="legend"><span class="scale"><span>hedges</span>&nbsp;{sw("d3")}{sw("d2")}{sw("d1")}{sw("calm")}{sw("u1")}{sw("u2")}{sw("u3")}&nbsp;<span>adds risk</span></span>'
              f'<span>steps at {", ".join(pc(s, 0) for s in SHARE_STEPS)} of ES; each cell shows a position\'s 1-day ES97.5 contribution, SEK, and its share</span></div>')
    grid = (f'<section class="sec" aria-labelledby="g-h"><div class="sec-h"><h2 id="g-h">Where the risk sits</h2>'
            f'<p class="cap">The {len(c1)} positions of the book, tinted by their share of the 1-day ES97.5. Click one for its 5-day figure. {how("contrib")}</p>{legend}</div>'
            f'<div class="map" style="--cols:{len(desks)}">{cells}</div></section>')

    # distribution, 1 and 5 days
    def dist(h, d, hidden):
        e, cnt = d["hist"]
        mk = [(-d["hl"]["es975"] / MSEK, "ES97.5", "es", "end"), (-d["hl"]["var99"] / MSEK, "VaR99", "var", "start")]
        return f'<div class="chart hz" data-h="{h}"{" hidden" if hidden else ""}>{svg_dist(e, cnt, mk, f"{h}-day P&amp;L distribution")}</div>'
    seg = '<span class="seg" role="group" aria-label="Horizon"><button type="button" data-h="1" aria-pressed="true">1 day</button><button type="button" data-h="5" aria-pressed="false">5 days</button></span>'
    pan_dist = (f'<div class="panel"><h2>P&amp;L distribution{how("dist")}{seg}</h2>'
                f'<p class="cap">Bar height is the scenario weight (%) at each P&amp;L in MSEK; the {h1["n"]:,} scenarios are the book of today revalued in full. VaR99 and ES97.5 sit in the left tail.</p>'
                + dist(1, h1, False) + dist(5, h5, True) + "</div>")
    pan_con = (f'<div class="panel"><h2>Contributions{how("contrib")}</h2><p class="cap">The contributions add to the 1-day ES97.5 exactly (SEK); a blue bar is a hedge.</p>'
               + hbars("By position type", h1["by_type"]) + hbars("By currency", h1["by_ccy"]) + "</div>")

    # sensitivities
    sens_rows = [("Parallel DV01, SEK per bp", *(f"{k} {n0(v)}" for k, v in S["dv01"].items()))]
    spot = ", ".join(f"{k.replace('INDEX.', '')} {n0(v)}" for k, v in S["spot_delta"].items())
    dv = ", ".join(f"{k} {n0(v)}" for k, v in S["dv01"].items())
    bk = S["buckets"]
    vega = "".join(f'<tr><td>{("1M", "3M", "6M", "1Y", "2Y")[k]}</td>' + "".join(f'<td class="n">{n0(v)}</td>' for v in r) + "</tr>" for k, (_, r) in enumerate(bk.iterrows()))
    pan_sens = (f'<div class="panel"><h2>Sensitivities{how("sens")}</h2>'
                f'<p class="cap">Bump-and-reprice through the code that prices a scenario, in SEK.</p>'
                f'<div class="tbl-wrap"><table><tbody><tr><th>Parallel DV01, per bp</th><td>{dv}</td></tr><tr><th>Spot delta, per 1%</th><td>{spot}</td></tr></tbody></table><table><thead><tr><th>Vega, SEK per vol pt</th>' + "".join(f'<th class="n">{c}</th>' for c in ("Wing −", "Put side", "ATM", "Call side", "Wing +")) + f'</tr></thead><tbody>{vega}</tbody></table></div></div>')

    # backtest
    brow = "".join(f'<tr><td>VaR{t}</td><td class="n">{sm[t]["kupiec"]["x"]} of {sm[t]["kupiec"]["n"]}</td><td class="n">{sm[t]["kupiec"]["expected"] * sm[t]["kupiec"]["n"]:.1f}</td><td class="n">{sm[t]["kupiec"]["pvalue"]:.2f}</td></tr>' for t in ("95", "90"))
    pan_bt = (f'<div class="panel"><h2>Backtest{how("backtest")}</h2>'
              f'<p class="cap"><b>A smoke test, not a verdict:</b> {bs["n_scen"]} scenarios a day on the last {bs["days"]} days; the full run is V2.16. Over {bf["days"]} days, {bf["lo"] + bf["hi"]} of {2 * bf["n"]} factor tails fail the 5% Kupiec line (about {0.05 * 2 * bf["n"]:.0f} by chance; {bf["lo_few"] + bf["hi_few"]} have too few exceptions, which is conservative).</p>'
              f'<div class="tbl-wrap"><table><thead><tr><th>Level</th><th class="n">Exceptions</th><th class="n">Expected</th><th class="n">Kupiec p</th></tr></thead><tbody>{brow}</tbody></table></div></div>')

    secs = (grid + pos_section(c1, c5, ps) + f'<section class="sec"><div class="two">{pan_dist}{pan_con}</div></section>'
            + f'<section class="sec"><div class="two even">{pan_sens}{pan_bt}</div></section>')
    dlg = ('<dialog id="dlg" aria-labelledby="dt"><div class="dlg-h"><div><h2 id="dt"></h2><div class="cap" id="ds"></div></div><button type="button" class="x" id="dx">Close</button></div>'
           f'<div class="dlg-b"><div class="facts" id="df"></div><p class="cap">ES97.5 contribution is a position\'s weighted mean P&amp;L over the worst 2.5% of scenarios. <a href="{WRITEUP}#contrib">How this is computed</a></p></div></dialog>')
    js = """const q = s => document.querySelector(s), qa = s => [...document.querySelectorAll(s)];
qa(".seg button").forEach(b => b.addEventListener("click", () => { qa(".seg button").forEach(x => x.setAttribute("aria-pressed", x.dataset.h === b.dataset.h)); qa(".hz").forEach(c => c.hidden = c.dataset.h !== b.dataset.h); }));
const dlg = q("#dlg");
qa(".cell").forEach(c => c.addEventListener("click", () => { const d = c.dataset;
  q("#dt").textContent = d.n; q("#ds").textContent = d.t + ", " + d.c;
  q("#df").innerHTML = [["1-day ES97.5, MSEK", d.c1], ["share of ES", d.s1], ["5-day ES97.5, MSEK", d.c5], ["share of 5-day ES", d.s5]].map(([l, v]) => "<div>" + l + "<b>" + v + "</b></div>").join("");
  dlg.showModal(); }));
q("#dx").addEventListener("click", () => dlg.close());
qa(".pos th[data-k]").forEach(h => h.addEventListener("click", () => { const k = +h.dataset.k, up = h.getAttribute("aria-sort") !== "descending", body = h.closest("table").tBodies[0];
  h.closest("tr").querySelectorAll("th[data-k]").forEach(x => x.setAttribute("aria-sort", "none")); h.setAttribute("aria-sort", up ? "descending" : "ascending");
  [...body.rows].sort((a, b) => (+a.cells[k + 1].dataset.v - +b.cells[k + 1].dataset.v) * (up ? -1 : 1)).forEach(r => body.append(r)); }));"""
    foot = (f'Synthetic data. 1-day and 5-day figures are filtered historical simulation with full revaluation, headline ES97.5 beside VaR99; the add-on is the vol residual the scenarios leave out. '
            f'<a href="{WRITEUP}">How it is computed</a> · <a href="curves_and_surfaces.html">curves and surfaces</a> · <a href="book.html">the book</a> · <a href="/#decisions">decisions board</a>.')
    return style.dashboard("Risk", f"Book of {pd.Timestamp(AS_OF):%d %b %Y} · built {pd.Timestamp.now():%d %b %Y %H:%M}", verdict, stats, secs, foot, extra=dlg, script=js, styles=("risk",))


def key_files(root: Path):
    """Every module under src/randr except randr.dashboard (page code only renders; it never changes a figure); the rule reads the path below root, not above it."""
    return sorted(p for p in root.rglob("*.py") if "dashboard" not in p.relative_to(root).parts)


def _compute_key():
    """Hash of everything figures() depends on: the code above the content marker (this script and the curves page's chart helper), every module in src/randr, the stored tables' bytes."""
    h = hashlib.sha256()
    for p in (Path(__file__), Path(__file__).with_name("build_curves_surfaces.py")):
        src = p.read_text(encoding="utf-8")
        h.update(src[:src.index("# ------------------------------------------------------------------ content")].encode())
    for f in key_files(Path(__file__).parents[1] / "src/randr"):
        h.update(f.read_bytes())
    for t in TABLES:
        h.update((derived.ROOT / f"{t}.parquet").read_bytes())
    h.update(derived.code_key("backtest").encode())          # the book and params config, the lock file and the batch tables' bytes, which figures() reads through load_book and load_snapshot
    return h.hexdigest()


def cached_figures(force=False):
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
    OUT.write_text(dash(F, S), encoding="utf-8")
    WRITE.write_text(writeup(F, S), encoding="utf-8")
    h = S["h"][1]["hl"]
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} kB) and {WRITE} ({WRITE.stat().st_size / 1e3:.0f} kB) | 1-day ES97.5 {h['es975']:,.0f}, VaR99 {h['var99']:,.0f}, add-on {S['h'][1]['addon']:,.0f}")


if __name__ == "__main__":
    main()
