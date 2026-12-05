"""Backtest tests and the pieces the daily run is made of (decision R4; SPEC §B9).

A day's forecast is the weighted scenario P&L of the held book (VaR99, VaR97.5, ES97.5); an exception is a realised next-day P&L below minus the VaR.
The 25% stress blend puts weight on a window of turbulent days, so the forecast is wider than the calm days' own distribution and the exceptions come
less often than the nominal level: `expected_rate` computes how often, from the day's own scenarios, and Kupiec is read against that rate, not 1% or 2.5%.

Losses are negative P&L throughout (as risk.measures); VaR and ES are positive losses.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.stats import chi2

from randr.book import load_book, period_flows, state, to_sek
from randr.canonical import derived
from randr.market.market import build_market
from randr.market.snapshot import load_snapshot
from randr.pricing import book as pricing_book
from randr.scenarios.shock import Scenarios

from .measures import var_es
from . import reval


def _ll(n: int, x: float, p: float) -> float:
    """x ln p + (n - x) ln (1 - p), with 0 ln 0 = 0."""
    return (x * np.log(p) if x else 0.0) + ((n - x) * np.log1p(-p) if n - x else 0.0)


def kupiec(n: int, x: int, p: float) -> dict:
    """Kupiec's proportion-of-failures test: x exceptions in n days against the expected rate p. LR ~ chi2(1) under the null."""
    rate = x / n if n else float("nan")
    if (p <= 0.0 and x) or (p >= 1.0 and x < n):          # an exception where none is expected (or the reverse): the likelihood ratio is infinite
        return dict(n=n, x=x, rate=rate, expected=p, lr=float("inf"), pvalue=0.0)
    lr = -2.0 * (_ll(n, x, p) - _ll(n, x, x / n if n else p))
    return dict(n=n, x=x, rate=rate, expected=p, lr=float(lr), pvalue=float(chi2.sf(lr, 1)))


def christoffersen(hits) -> dict:
    """Christoffersen's independence test on a 0/1 exception sequence: do exceptions cluster? LR ~ chi2(1)."""
    h = np.asarray(hits, int)
    if len(h) < 2:                                       # no transition to count: the test says nothing
        return dict(n00=0, n01=0, n10=0, n11=0, lr_ind=float("nan"), pvalue=float("nan"))
    a, b = h[:-1], h[1:]
    n00, n01 = int(((a == 0) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n10, n11 = int(((a == 1) & (b == 0)).sum()), int(((a == 1) & (b == 1)).sum())
    p01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    p11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    p = (n01 + n11) / (n00 + n01 + n10 + n11)

    def ll(k0, k1, q):
        return (k1 * np.log(q) if k1 else 0.0) + (k0 * np.log1p(-q) if k0 else 0.0)

    lr = -2.0 * (ll(n00 + n10, n01 + n11, p) - ll(n00, n01, p01) - ll(n10, n11, p11))
    return dict(n00=n00, n01=n01, n10=n10, n11=n11, lr_ind=float(lr), pvalue=float(chi2.sf(lr, 1)))


def christoffersen_cc(hits, p: float) -> dict:
    """Conditional coverage: Kupiec's LR at the expected rate p plus the independence LR, chi2(2)."""
    ind, uc = christoffersen(hits), kupiec(len(hits), int(np.sum(hits)), p)
    lr = ind["lr_ind"] + uc["lr"]
    return {**ind, "lr_cc": lr, "pvalue": float(chi2.sf(lr, 2))}      # the joint p replaces the independence p


def acerbi_szekely(pnl, var, es, a: float) -> float:
    """Acerbi-Szekely Z2 at level a: sum_t X_t I_t / (N a ES_t) + 1, with I_t = [X_t <= -var_t] and ES_t = es_t the forecast loss on an exception
    (var and es are positive losses, X the P&L). It is zero when the tail is right in size and shape and negative when realised exception losses exceed the forecast."""
    x, v, e = (np.asarray(z, float) for z in (pnl, var, es))
    hit = x <= -v
    return float(np.sum(np.where(hit, x / e, 0.0)) / (len(x) * a) + 1.0)


def expected_rate(pnl, wt, stress, var: float) -> float:
    """How often a realised day is expected to fall at or below -var when it comes from the calm scenarios alone: the non-stress weight of
    scenarios with P&L <= -var over the non-stress weight. With no stress blend this is the nominal level; with it, below."""
    pnl, wt, stress = np.asarray(pnl, float), np.asarray(wt, float), np.asarray(stress, bool)
    w = np.where(stress, 0.0, wt)
    return float(w[pnl <= -var].sum() / w.sum())


LEVELS = {"99": 0.01, "975": 0.025}            # tag -> tail probability: the VaR level and the ES level of R3
SMOKE_LEVELS = {"95": 0.05, "90": 0.10}        # the reduced smoke run: wider tails, so a few hundred scenarios still put several in the tail


def day_forecast(pnl, wt, stress, levels: dict = LEVELS) -> dict:
    """The forecasts and expected exception rates of one day from its total scenario P&L, at each level: var{tag}, es{tag}, exp{tag}."""
    out = {}
    for tag, a in levels.items():
        v, e = var_es(pnl, wt, a)
        out.update({f"var{tag}": v, f"es{tag}": e, f"exp{tag}": expected_rate(pnl, wt, stress, v)})
    return out


def summary(df: pd.DataFrame, real: str, suffix: str = "", levels: dict = LEVELS) -> dict:
    """All the tests on a series of days (columns date-ordered, `real` the realised P&L, var/es/exp of each level's tag with `suffix`);
    the Acerbi-Szekely test is at the last level, the ES one, read at that level's mean expected rate (the stress blend puts it below the nominal
    level, and the test's 1/(N a) scaling must use the rate the model actually predicts)."""
    d = df.dropna(subset=[real])
    x = d[real].to_numpy()
    out = {}
    for tag, a in levels.items():
        v, p = d[f"var{tag}{suffix}"].to_numpy(), float(d[f"exp{tag}{suffix}"].mean())
        h = x <= -v
        out[tag] = dict(kupiec=kupiec(len(x), int(h.sum()), p), kupiec_nominal=kupiec(len(x), int(h.sum()), a),
                        christoffersen=christoffersen(h), cc=christoffersen_cc(h, p))
    tag = list(levels)[-1]
    out["as" + tag] = acerbi_szekely(x, d[f"var{tag}{suffix}"].to_numpy(), d[f"es{tag}{suffix}"].to_numpy(), float(d[f"exp{tag}{suffix}"].mean()))
    return out


class Subset:
    """A seeded random subset of n scenarios drawn in proportion to their weights (without replacement), each then weighted 1/n. The stress share
    stays about what it was. It stands for the full scenario set where a day must be cheap (the smoke run): its tail rests on far fewer scenarios."""

    def __init__(self, sc, n: int, seed: int = 0):
        w = np.asarray(sc.weights, float)
        self.sc, self.idx = sc, np.sort(np.random.default_rng(seed).choice(len(w), n, replace=False, p=w / w.sum()))
        self.weights, self.stress = np.full(n, 1.0 / n), np.asarray(sc.stress)[self.idx]

    def __len__(self):
        return len(self.idx)

    def snapshot(self, i, plain=False):
        return self.sc.snapshot(int(self.idx[i]), plain=plain)


def weighted_quantile(x, wt, q: float) -> float:
    x, wt = np.asarray(x, float), np.asarray(wt, float)
    o = np.argsort(x, kind="stable")
    cw = np.cumsum(wt[o]) / wt.sum()
    return float(x[o][min(np.searchsorted(cw, q), len(x) - 1)])


def factor_exceptions(moves, wt, stress, realised, names, q: float = 0.01, live=None) -> pd.DataFrame:
    """Per factor on one day: the weighted q and 1-q quantiles of the scenario moves, the realised next-day move, and how often a calm day is
    expected to fall strictly outside each (as `expected_rate`, with strict inequalities: a realised zero that sits on a zero quantile is a tie, not an
    exception). A factor with no scenario move (NaN or all zero) is left out; `live`, when given, is the set of factor names the day's snapshot has."""
    rows = []
    m = np.asarray(moves, float)
    wt, stress = np.asarray(wt, float), np.asarray(stress, bool)
    wc = np.where(stress, 0.0, wt)
    for j, f in enumerate(names):
        c = m[:, j]
        r = realised.get(f, np.nan)
        if (live is not None and f not in live) or not np.isfinite(r) or not np.isfinite(c).all() or not c.any():
            continue
        lo, hi = weighted_quantile(c, wt, q), weighted_quantile(c, wt, 1 - q)
        rows.append(dict(factor=f, lo=lo, hi=hi, realised=r, exp_lo=float(wc[c < lo].sum() / wc.sum()), exp_hi=float(wc[c > hi].sum() / wc.sum())))
    return pd.DataFrame(rows)


def factor_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per factor over the days: exceptions strictly below the low and above the high quantile, against the expected rates (Kupiec on each tail)."""
    out = []
    for f, g in df.groupby("factor"):
        lo, hi = g.realised < g.lo, g.realised > g.hi
        k_lo, k_hi = kupiec(len(g), int(lo.sum()), float(g.exp_lo.mean())), kupiec(len(g), int(hi.sum()), float(g.exp_hi.mean()))
        out.append(dict(factor=f, n=len(g), hits_lo=int(lo.sum()), exp_lo=k_lo["expected"] * len(g), p_lo=k_lo["pvalue"],
                        hits_hi=int(hi.sum()), exp_hi=k_hi["expected"] * len(g), p_hi=k_hi["pvalue"]))
    return pd.DataFrame(out).set_index("factor")


# ---------------------------------------------------------------- the daily driver (moved from scripts/build_backtest.py: model code belongs under the tables' key)

MIN_LOOK = 500            # days of history a day needs to be forecast (the filter has the floor over at most 1000)
BS = ".bs"                # the proxy's barrier row: the closed-form value beside the engine's


def held_book():
    """The book with every position's first lot dated from the beginning: before the inception day it holds what it held on it."""
    b = load_book()
    pos = tuple(replace(p, lots=((pd.Timestamp("1900-01-01").date(), p.lots[0][1]),) + p.lots[1:]) for p in b.positions)
    return replace(b, positions=pos)


def value_both(book, market, st, ctx):
    """pricing.book.value, plus a row 'BARRIER...bs' with the closed-form barrier in SEK (the proxy's value of that position)."""
    df = pricing_book.value(book, market, st, ctx)
    b = df[df.type == "BARRIER"]
    extra = b.assign(id=b.id + BS, sek=b.bench_local * b.fx, local=b.bench_local)
    return pd.concat([df, extra], ignore_index=True)


def value_proxy(book, market, st, ctx):
    """The proxy: the book without its barrier by the model, the closed-form barrier in its place."""
    rest = replace(book, positions=tuple(p for p in book.positions if p.type != "BARRIER"))
    df = pricing_book.value(rest, market, st, ctx)
    rows = []
    for p in book.of_type("BARRIER"):
        q = p.qty(market.date)
        terms = dict(p.terms, id=p.id, ccy=p.ccy)
        local = q * pricing_book.BENCH["BARRIER"](terms, market, st, ctx) if q else 0.0
        rows.append(dict(id=p.id + BS, type="BARRIER", ccy=p.ccy, qty=q, local=local, fx=to_sek(market.snap.fx, p.ccy), sek=local * to_sek(market.snap.fx, p.ccy)))
    return pd.concat([df, pd.DataFrame(rows)], ignore_index=True)


def period_cash(book, st, t, t_next, fx: dict) -> float:
    """SEK paid to the book in (t, t_next] for pre-inception held_book() days; 0.0 once t >= book.inception because State.cash settles flows."""
    t, t_next = pd.Timestamp(t), pd.Timestamp(t_next)
    if t >= pd.Timestamp(book.inception):
        return 0.0
    flows = period_flows(book, st, t, t_next)
    return float(sum(to_sek(fx, ccy) * amt for ccy, amt in flows.items()))


def _totals(pnl, base, which):
    """Total P&L per scenario and the NAV of the book, 'full' = the engine's barrier, 'proxy' = the closed-form one."""
    drop = [c for c in pnl.columns if c.endswith(BS)] if which == "full" else [c for c in pnl.columns if c.startswith("BARRIER") and not c.endswith(BS)]
    keep = [c for c in pnl.columns if c not in drop]
    return pnl[keep].sum(axis=1).to_numpy(), float(base[keep].sum())


def live_factors(snap, names) -> set:
    """The factors the day's snapshot has: a dividend factor of a year that has passed has no point in it (the shock never applies it)."""
    out = set()
    for f in names:
        if f.startswith("div|"):
            _, u, y = f.split("|")
            if u in snap.div_pts and int(y) in snap.div_pts[u].index:
                out.add(f)
        else:
            out.add(f)
    return out


def factor_rows(sc, t, t_next, dx, snap=None):
    """Each factor's realised move from t to t_next against the quantiles of its scenario moves on t (no pricing)."""
    r = dx.loc[(pd.Timestamp(t) < dx.index) & (dx.index <= pd.Timestamp(t_next))].sum()
    live = live_factors(snap, sc.factors) if snap is not None else None
    fac = factor_exceptions(sc.moves, sc.weights, sc.stress, r.to_dict(), sc.factors, live=live)
    fac.insert(0, "date", pd.Timestamp(t))
    return fac


def run_day(book, t, t_next, full, dx, ctx, n_scen=None, levels=LEVELS):
    """One day's forecast and realised P&L. n_scen: price a seeded subset of the scenarios (the smoke run) and forecast at `levels`.
    Realised P&L is the next day's NAV minus the day's plus the payments made in between (period_cash)."""
    snap = load_snapshot(t)
    sc = Scenarios(snap, 1)
    full_sc = sc
    if n_scen:
        sc = Subset(sc, n_scen)
    pnl, base = reval.pnl_matrix(book, snap, sc, ctx, pricer=value_both if full else value_proxy)
    kinds = ("full", "proxy") if full else ("proxy",)
    row = dict(date=pd.Timestamp(t), next_date=pd.Timestamp(t_next), full=full, n_scen=len(sc))
    s2 = load_snapshot(t_next)
    m2, st2 = build_market(s2), state(book, s2.date)
    nav2 = (value_both if full else value_proxy)(book, m2, st2, ctx).set_index("id").sek
    paid = period_cash(book, st2, t, t_next, s2.fx)
    for k in kinds:
        tot, nav = _totals(pnl, base, k)
        tag = "_f" if k == "full" else "_p"
        drop = [c for c in nav2.index if (c.endswith(BS) if k == "full" else (c.startswith("BARRIER") and not c.endswith(BS)))]
        row.update({f"{n}{tag}": v for n, v in day_forecast(tot, sc.weights, sc.stress, levels).items()})
        row[f"nav{tag}"], row[f"real{tag}"] = nav, float(nav2.drop(drop).sum()) + paid - nav
    row["paid"] = paid
    return row, (None if n_scen else factor_rows(full_sc, t, t_next, dx, snap))


def plan():
    """The book and the days to run: (t, next day, full engine?) for every day with MIN_LOOK days of history and a grid on both days."""
    v = derived.read("vol_checks")
    days = sorted(pd.to_datetime(v.date.unique()))
    ok = set(pd.to_datetime(v.groupby("date").uid.nunique().loc[lambda n: n == v.uid.nunique()].index))      # a day needs a grid for every index
    book = held_book()
    inc = pd.Timestamp(book.inception)
    return book, [(days[i], days[i + 1], days[i] >= inc) for i in range(MIN_LOOK, len(days) - 1) if days[i] in ok and days[i + 1] in ok]
