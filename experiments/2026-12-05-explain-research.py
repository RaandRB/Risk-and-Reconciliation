"""Research measurements for decision cards E1-E6 (2026-12-05)."""
from __future__ import annotations

import time
import numpy as np
import pandas as pd

from randr.book import load_book, state, to_sek
from randr.canonical import market as canon
from randr.conventions.daycount import yf
from randr.conventions.instruments import BondTerms
from randr.curves.bonds import bond_cashflows
from randr.market.market import build_market
from randr.market.snapshot import load_snapshot
from randr.pricing import book as pb, bergomi as bg, slv, basket as bk
from randr.pricing.ctx import PricingContext
from randr.pricing.instruments import irs_periods

b = load_book()
ctx = PricingContext()

print("=== 1. CANONICAL RATE FIXINGS & FX SOURCES ===")
rf = canon.load("data/canonical", "rate_fixings", start="2025-12-01", end="2026-11-27")
print("Rate fixings index_ids:", rf["index_id"].unique().tolist())
for iid, g in rf.groupby("index_id"):
    print(f"  {iid}: n={len(g)}, min={g.value.min():.5f}, max={g.value.max():.5f}, last={g.sort_values('date').iloc[-1].value:.5f}")

fx = canon.load("data/canonical", "fx_eod", start="2025-12-01", end="2026-11-27")
print("FX sources:", fx["source"].unique().tolist())
piv = fx.pivot_table(index=["date", "instrument_id"], columns="source", values="mid").dropna()
if "ecb/fx_reference" in piv.columns and "fxfeed/spot_snapshot" in piv.columns:
    rel_bp = (piv["ecb/fx_reference"] / piv["fxfeed/spot_snapshot"] - 1.0) * 1e4
    for pid, g in rel_bp.groupby(level=1):
        print(f"  {pid} (ecb - snap) bp: mean={g.mean():.2f}, sd={g.std():.2f}, max_abs={g.abs().max():.2f}")

print("\n=== 2. WINDOW CASH FLOWS (2025-12-01 to 2026-11-27) ===")
t_start, t_end = pd.Timestamp("2025-12-01"), pd.Timestamp("2026-11-27")
st_end = state(b, t_end)
for p in b.positions:
    if p.type == "BOND":
        bt = BondTerms(p.terms["coupon"] * 100, p.terms["maturity_date"], p.ccy, p.terms.get("coupon_freq", 1), p.terms.get("issue_date"))
        a_cf = bond_cashflows(bt, t_start.date()).amount
        b_cf = bond_cashflows(bt, t_end.date()).amount
        paid_cf = a_cf[:len(a_cf) - len(b_cf)]
        for amt_cf in paid_cf:
            print(f"  BOND {p.id} ({p.ccy}): paid coupon amount={p.qty(t_end.date())/100 * amt_cf:,.2f} {p.ccy}")
    elif p.type == "IRS":
        tm = dict(p.terms, ccy=p.ccy)
        _, fix, flt = irs_periods(tm)
        fix_s = st_end.fixings[tm["float_index_id"]]
        for s, e in fix:
            if t_start.date() < e <= t_end.date():
                amt = -p.qty(e) * tm["notional"] * tm["fixed_rate"] * yf(s, e, tm["fixed_day_count"])
                print(f"  IRS FIXED {p.id} ({p.ccy}): {e} amount={amt:,.2f} {p.ccy}")
        for s, e in flt:
            if t_start.date() < e <= t_end.date():
                r = float(fix_s.loc[:np.datetime64(s)].iloc[-1]) + tm["float_spread"]
                amt = p.qty(e) * tm["notional"] * r * yf(s, e, "ACT/360")
                print(f"  IRS FLOAT {p.id} ({p.ccy}): {e} rate={r*100:.4f}% amount={amt:,.2f} {p.ccy}")
    elif p.type == "OPT":
        e = p.terms["expiry"]
        if t_start.date() < e <= t_end.date():
            ix = canon.load("data/canonical", "index_eod", start=str(e), end=str(e))
            S = float(ix[ix.instrument_id == p.terms["underlying_id"]].iloc[0].close)
            pay = max(p.terms["strike"] - S, 0.0) if p.terms["cp"] == "P" else max(S - p.terms["strike"], 0.0)
            print(f"  OPT EXPIRY {p.id} ({p.ccy}): {e} S={S:.2f} strike={p.terms['strike']} payoff={p.qty(e)*p.terms['multiplier']*pay:,.2f} {p.ccy}")

print("\n=== 3. PRICER TIMING & MC NOISE ON 2026-11-27 ===")
s_last = load_snapshot("2026-11-27")
m_last = build_market(s_last)
for pid in ["BARRIER.SX5E.0001", "VOLSWAP.SX5E.0001", "BASKET.SEK.0001"]:
    p = b.get(pid)
    terms = dict(p.terms, id=p.id, ccy=p.ccy)
    t0 = time.perf_counter()
    vals = []
    for sd in range(10):
        c_i = PricingContext(seed=1000 + sd)
        vals.append(pb.PRICERS[p.type](terms, m_last, st_end, c_i) * p.qty(s_last.date) * to_sek(s_last.fx, p.ccy))
    dt_s = (time.perf_counter() - t0) / 10
    arr = np.array(vals)
    print(f"  {pid}: mean={arr.mean():,.0f} SEK, sd_across_seeds={arr.std(ddof=1):,.0f} SEK ({arr.std(ddof=1)/1e8*1e4:.3f} bp NAV), time={dt_s:.3f}s/eval")

# Breakdown SLV calibrate vs simulate
p_bar = b.get("BARRIER.SX5E.0001")
terms_bar = dict(p_bar.terms, id=p_bar.id, ccy=p_bar.ccy)
T_bar = (pd.Timestamp(terms_bar["expiry"]) - s_last.date).days / 365.0
u_bar = terms_bar["underlying_id"]
b_par = bg.load_bergomi(u_bar, s_last.date.date())
n_steps = max(int(np.ceil(T_bar * slv.STEPS_PER_YEAR)), 1)
ts = np.linspace(0.0, T_bar, n_steps + 1)
lnF = np.r_[np.log(s_last.spots[u_bar]), np.log(m_last.index_fwd(u_bar, ts[1:]))]
t0 = time.perf_counter()
lev = slv.calibrate(m_last.surfaces[u_bar], lnF, T_bar, b_par.rho_sv, b_par.nu, b_par.k1, ctx.eta, ctx.paths, ctx.bins, ctx.seed)
t1 = time.perf_counter()
_ = slv.simulate(lev, lnF, b_par.rho_sv, b_par.nu, b_par.k1, ctx.eta, ctx.paths, ctx.seed, np.log(terms_bar["barrier"]))
t2 = time.perf_counter()
print(f"  SLV breakdown: calibrate={t1-t0:.3f}s, simulate={t2-t1:.3f}s")

print("\n=== 4. MONTHLY BERGOMI REFIT JUMP ON 2026-11-27 MARKET ===")
# Compare 2026-10-31 vs 2026-11-30 Bergomi params on 2026-11-27 market
b_oct = bg.load_bergomi("INDEX.SX5E", "2026-11-01")
b_nov = bg.load_bergomi("INDEX.SX5E", "2026-12-01")
print(f"  Bergomi SX5E Oct->Nov params: nu {b_oct.nu:.4f}->{b_nov.nu:.4f}, rho_sv {b_oct.rho_sv:.4f}->{b_nov.rho_sv:.4f}")
for pid in ["VOLSWAP.SX5E.0001", "BARRIER.SX5E.0001"]:
    p = b.get(pid)
    terms = dict(p.terms, id=p.id, ccy=p.ccy)
    # Use PricingContext.bergomi if supported, or check bergomi.py
    v1 = pb.PRICERS[p.type](terms, m_last, st_end, PricingContext(bergomi=b_oct)) * to_sek(s_last.fx, p.ccy)
    v2 = pb.PRICERS[p.type](terms, m_last, st_end, PricingContext(bergomi=b_nov)) * to_sek(s_last.fx, p.ccy)
    print(f"  {pid} jump (Oct->Nov params): {v2 - v1:,.0f} SEK ({(v2-v1)/1e8*1e4:.3f} bp NAV)")
