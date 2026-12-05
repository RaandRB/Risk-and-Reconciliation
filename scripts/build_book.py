"""Build config/book.yaml from config/book_rules.yaml and the inception day's market, register the OTC trades in the canonical universe,
and write reports/book.html (the day-1 table).

    uv run python scripts/build_params.py     # first: the basket correlation
    uv run python scripts/build_book.py
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from randr.book import Book, Position, load_book, state, to_sek
from randr.canonical import io, universe
from randr.conventions.calendar import adjust, calendar
from randr.conventions.schedule import add_months, tenor_end
from randr.market.market import build_market
from randr.market.snapshot import bond_terms, load_snapshot
from randr.pricing import book as pb
from randr.pricing import instruments as ins
from randr.pricing import varswap as vs
from randr.pricing.closed import volswap_fair
from randr.pricing.ctx import PricingContext

RULES = Path("config/book_rules.yaml")
OUT = Path("config/book.yaml")
PAGE = Path("reports/book.html")
CANON = Path("data/canonical")
SX = "INDEX.SX5E"
CCY = {"INDEX.SX5E": "EUR", "INDEX.SPX": "USD", "INDEX.OMXS30": "SEK"}


def _irs_terms(pid, d0, maturity, notional, rate):
    cal = calendar("SE")
    return dict(ccy="SEK", trade_date=d0, effective_date=cal.add(d0, 2), maturity_date=maturity, notional=notional, pay_fixed=True,
                fixed_rate=rate, fixed_freq=1, fixed_day_count="30/360", float_index_id="RATE.STIBOR.3M", float_freq=4, float_spread=0.0)


def build(rules: dict) -> tuple[dict, dict]:
    d0 = rules["inception"]
    snap = load_snapshot(d0)
    mk = build_market(snap)
    S, fx = snap.spots, snap.fx
    lots0 = lambda q: [dict(date=d0, qty=q)]
    pos = []

    def add(pid, typ, ccy, terms, lots):
        pos.append(dict(id=pid, type=typ, ccy=ccy, terms=terms, lots=lots))

    for u, msek in rules["equity_msek"].items():
        units = msek * 1e6 / (S[u] * to_sek(fx, CCY[u]))
        lots = lots0(units)
        if u == "INDEX.OMXS30":
            lots.append(dict(date=rules["sell_half_omxs30"], qty=-units / 2))
        add(f"EQ.{u[6:]}", "INDEX", CCY[u], dict(underlying_id=u), lots)
    bt, term_tab = bond_terms(str(CANON)), io.read_table(CANON / "universe/terms/BOND.parquet")
    for b, nominal in rules["bonds"].items():
        r = term_tab[term_tab.instrument_id == b].iloc[-1]
        add(b, "BOND", r.ccy, dict(issuer=r.issuer, coupon=float(r.coupon), coupon_freq=int(r.coupon_freq), issue_date=r.issue_date,
                                    maturity_date=r.maturity_date, day_count=r.day_cnt if "day_cnt" in r else r.day_count, redemption=float(r.redemption)),
            lots0(nominal))
    o = rules["oesx_puts"]
    for e in o["expiries"]:
        add(f"OPT.OESX.{e:%Y%m%d}.P.{o['strike']}", "OPT", "EUR",
            dict(underlying_id=SX, exchange="Eurex", root="OESX", expiry=e, strike=float(o["strike"]), cp="P", exercise="european",
                 settlement="cash", multiplier=10.0, tick_size=0.1), lots0(o["contracts"]))
    dummy = Book(d0, rules["nav"], 0.0, ())
    st0 = state(dummy, d0)
    i = rules["irs"]
    eff = calendar("SE").add(d0, 2)
    mat = adjust(tenor_end(eff, i["tenor"]), "MF", calendar("SE"))
    t1 = _irs_terms("IRS.SEK.0001", d0, mat, i["notional"], 0.0)
    t1["fixed_rate"] = ins.irs_par(dict(t1, id="IRS.SEK.0001"), mk, st0, None)
    add("IRS.SEK.0001", "IRS", "SEK", t1, lots0(1.0))
    d2 = i["increase"]["date"]
    mk2 = build_market(load_snapshot(d2))
    t2 = _irs_terms("IRS.SEK.0002", d2, mat, i["increase"]["notional"], 0.0)
    t2["fixed_rate"] = ins.irs_par(dict(t2, id="IRS.SEK.0002"), mk2, state(dummy, d2), None)
    add("IRS.SEK.0002", "IRS", "SEK", t2, [dict(date=d2, qty=1.0)])
    b = rules["barrier"]
    exp = add_months(d0, 12 * b["years"])
    add("BARRIER.SX5E.0001", "BARRIER", "EUR",
        dict(underlying_id=SX, trade_date=d0, expiry=exp, strike=b["strike"] * S[SX], cp="P", barrier=b["barrier"] * S[SX], barrier_type="down-and-in",
             monitoring="daily_close", rebate=0.0, quantity=b["notional_eur"] / S[SX]), lots0(1.0))
    sw = rules["swaps"]
    exp = add_months(d0, 12 * sw["years"])
    base = dict(underlying_id=SX, trade_date=d0, start_date=d0, expiry=exp, vega_notional=float(sw["vega_eur"]), annualisation=252)
    tv = dict(base, strike_vol=0.2, cap=0.0)
    probe = dict(tv, id="VARSWAP.SX5E.0001", ccy="EUR")
    _, krep, share, _ = vs.fair_variance(probe, mk, st0, None)
    tv["strike_vol"] = float(np.sqrt(krep))
    add("VARSWAP.SX5E.0001", "VARSWAP", "EUR", tv, lots0(-1.0))
    add("VOLSWAP.SX5E.0001", "VOLSWAP", "EUR", dict(base, strike_vol=float(volswap_fair(krep, 1.0, PricingContext().var_rel))), lots0(1.0))
    k = rules["basket"]
    ids = [SX, "INDEX.SPX", "INDEX.OMXS30"]
    add("BASKET.SEK.0001", "BASKET", "SEK",
        dict(underlying_ids=ids, weights=[1 / 3] * 3, initial_levels=[float(S[u]) for u in ids], strike=1.0, cp="C", trade_date=d0,
             expiry=add_months(d0, 12 * k["years"]), notional=float(k["notional"]), quanto=False), lots0(1.0))
    for ccy in ("SEK", "EUR", "USD"):
        add(f"CASH.{ccy}", "CASH", ccy, {}, lots0(1.0))
    cfg = dict(inception=d0, nav=float(rules["nav"]), cash_inception=0.0, positions=pos)
    return cfg, dict(krep=krep, share=share)


def _dump(cfg) -> str:
    def conv(x):
        if isinstance(x, dict):
            return {k: conv(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [conv(v) for v in x]
        if isinstance(x, (np.floating, np.integer)):
            return x.item()
        if isinstance(x, (pd.Timestamp, dt.datetime)):
            return x.date()
        return x
    return "# Generated by scripts/build_book.py from config/book_rules.yaml; edit a position here, it is read as written.\n" + yaml.safe_dump(conv(cfg), sort_keys=False)


def main():
    rules = yaml.safe_load(RULES.read_text())
    cfg, info = build(rules)
    OUT.write_text(_dump(cfg))
    book = load_book()
    mk = build_market(load_snapshot(book.inception))
    st = state(book, book.inception)
    v = pb.value(book, mk, st)
    others = v[v.type != "CASH"].sek.sum()
    cfg["cash_inception"] = float(book.nav - others)
    OUT.write_text(_dump(cfg))
    book = load_book()
    st = state(book, book.inception)
    v = pb.value(book, mk, st)
    print(v.to_string())
    print("NAV", v.sek.sum(), "variance share outside 60-140%:", info["share"])
    PAGE.write_text(page(v, info, book))


def page(v, info, book) -> str:
    rows = "".join(f"<tr><td>{r.id}</td><td>{r.type}</td><td>{r.ccy}</td><td class=n>{r.qty:,.2f}</td><td class=n>{r.local:,.0f}</td><td class=n>{r.sek:,.0f}</td>"
                   f"<td class=n>{100 * r.nav_share:.2f}%</td></tr>" for r in v.itertuples())
    return f"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>The book on day 1</title>
<style>body{{font:15px/1.5 system-ui,sans-serif;max-width:1000px;margin:2rem auto;padding:0 1rem;color:#1c2330}}table{{border-collapse:collapse;width:100%}}
td,th{{padding:.35rem .6rem;border-bottom:1px solid #dde}}th{{text-align:left;background:#f3f5f9}}.n{{text-align:right;font-variant-numeric:tabular-nums}}
.wrap{{overflow-x:auto}}</style>
<h1>The book on day 1 ({book.inception})</h1>
<p>Market value and share of NAV per position, SEK. NAV {v.sek.sum():,.0f}. The OTC terms are set by rule from this day's market
(<code>config/book_rules.yaml</code> to <code>config/book.yaml</code>, decided B1). Cash balances the book to NAV. The variance swap strike is the replicated
variance of this day's surface; {100 * info['share']:.1f}% of it comes from strikes outside 60 to 140% of the forward.</p>
<div class=wrap><table><tr><th>Position<th>Type<th>Ccy<th class=n>Quantity<th class=n>Value, own ccy<th class=n>Value, SEK<th class=n>NAV share</tr>{rows}
<tr><th colspan=5>NAV<th class=n>{v.sek.sum():,.0f}<th class=n>100.00%</tr></table></div>
<p><a href="/">Back to the board</a></p>"""


if __name__ == "__main__":
    main()
