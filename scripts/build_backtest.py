"""The backtest (decision R4): the held book's one-day forecast on every day with a lookback, against the next day's realised P&L.

    uv run python scripts/build_backtest.py --days 3            # time a few days (window days from the end of the 232; stores nothing)
    uv run python scripts/build_backtest.py                     # the full run, resumable: a finished day's shard is kept and skipped
    uv run python scripts/build_backtest.py --collect           # the shards -> data/derived backtest and backtest_factor, and the report
    uv run python scripts/build_backtest.py --factors           # V1: the per-factor backtest alone, every day, no pricing (minutes) -> backtest_factor
    uv run python scripts/build_backtest.py --smoke             # V1: the reduced full run, 120 scenarios, last 15 window days, VaR95 / ES90 -> backtest_smoke

A day costs a Scenarios build and one pricing of the book per scenario (the market rebuild is most of it). The 232 window days (from the book's inception)
run the full engine and also yield the proxy for free, since the closed-form barrier (Reiner-Rubinstein with the BGK shift) is the book's bench column;
the days before it run the proxy alone, as long as the day has backtest.MIN_LOOK days of history. The book is the 1 Dec 2025 book held constant before its inception
(the opening lots date from the start), the barrier's knock-in state is what state() gives from its trade date (not knocked before it), cash is the state's.
Realised P&L is the next day's NAV minus the day's plus the coupons and swap payments made in between, priced the same way (the engine for full days, the proxy for proxy days).
"""
import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from randr.canonical import derived
from randr.pricing.ctx import PricingContext
from randr.risk import backtest
from randr.risk.backtest import factor_rows, plan, run_day
from randr.market.snapshot import load_snapshot
from randr.scenarios.factors import changes, levels
from randr.scenarios.shock import Scenarios

SHARDS = Path("data/_cache")


def shard_dir(tag="backtest"):
    return SHARDS / f"{tag}_{derived.code_key('backtest_smoke' if 'smoke' in tag else 'backtest')}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, help="time this many window days, store nothing")
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--proxy-step", type=int, default=1, help="run every k-th proxy-only day (the window days are all run)")
    ap.add_argument("--factors", action="store_true", help="the per-factor backtest alone, every day (no pricing)")
    ap.add_argument("--smoke", action="store_true", help="the reduced full run: --scenarios scenarios a day on the last --last window days, at VaR95/ES90")
    ap.add_argument("--scenarios", type=int, default=120)
    ap.add_argument("--last", type=int, default=15)
    a = ap.parse_args()
    book, days = plan()
    if a.collect:
        return collect()
    ctx = PricingContext()
    dx = changes(levels(None, derived.read("vol_checks").date.max()))
    if a.factors:
        return run_factors(days, dx)
    if a.smoke:
        return run_smoke(book, [d for d in days if d[2]][-a.last:], dx, ctx, a.scenarios)
    out = shard_dir()
    if a.days:
        for t, tn, full in [d for d in days if d[2]][-a.days:] + [d for d in days if not d[2]][-a.days:]:
            t0 = time.perf_counter()
            row, fac = run_day(book, t, tn, full, dx, ctx)
            print(f"{t.date()} {'full' if full else 'proxy'}: {time.perf_counter() - t0:.0f} s, {row['n_scen']} scenarios, "
                  f"es975_p {row['es975_p']:,.0f} real_p {row['real_p']:,.0f}" + (f" es975_f {row['es975_f']:,.0f} real_f {row['real_f']:,.0f}" if full else ""), flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    todo = [d for k, d in enumerate(days) if d[2] or k % a.proxy_step == 0]
    for t, tn, full in todo:
        f = out / f"{t.date()}.pkl"
        if f.exists():
            continue
        t0 = time.perf_counter()
        res = run_day(book, t, tn, full, dx, ctx)
        pickle.dump(res, open(f.with_suffix(".tmp"), "wb"))
        f.with_suffix(".tmp").rename(f)                          # a half-written shard never counts as done
        print(f"{t.date()} {'full' if full else 'proxy'} {time.perf_counter() - t0:.0f} s ({len(list(out.glob('*.pkl')))}/{len(todo)})", flush=True)


def run_factors(days, dx):
    """The per-factor backtest on every day of the plan: one cheap Scenarios build a day (no vol scores, no pricing), stored as backtest_factor."""
    out, t0, parts = shard_dir("factors"), time.perf_counter(), []
    out.mkdir(parents=True, exist_ok=True)
    for t, tn, _ in days:
        f = out / f"{t.date()}.pkl"
        if not f.exists():
            snap = load_snapshot(t)
            fac = factor_rows(Scenarios(snap, 1, with_vol=False), t, tn, dx, snap)
            pickle.dump(fac, open(f.with_suffix(".tmp"), "wb"))
            f.with_suffix(".tmp").rename(f)
        parts.append(pickle.load(open(f, "rb")))
        if len(parts) % 50 == 0:
            print(f"  {len(parts)}/{len(days)} {time.perf_counter() - t0:.0f} s", flush=True)
    fac = pd.concat(parts, ignore_index=True)
    derived.write("backtest_factor", fac)
    ft = backtest.factor_table(fac)
    print(f"{len(days)} days, {len(ft)} factors, {len(fac)} rows stored; {int((ft.p_lo < 0.05).sum())} below and {int((ft.p_hi < 0.05).sum())} above the 5% Kupiec line "
          f"(expect about {0.05 * len(ft):.0f} of each if the days were independent)")


def run_smoke(book, days, dx, ctx, n):
    """The reduced full run: n scenarios a day on the given (last window) days, forecast at the smoke levels. Stored as backtest_smoke; flagged on the page."""
    out = shard_dir("smoke")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for t, tn, full in days:
        f = out / f"{t.date()}_{n}.pkl"
        if not f.exists():
            t0 = time.perf_counter()
            row, _ = run_day(book, t, tn, full, dx, ctx, n_scen=n, levels=backtest.SMOKE_LEVELS)
            pickle.dump(row, open(f.with_suffix(".tmp"), "wb"))
            f.with_suffix(".tmp").rename(f)
            print(f"{t.date()} {time.perf_counter() - t0:.0f} s: es90_f {row['es90_f']:,.0f} var95_f {row['var95_f']:,.0f} real_f {row['real_f']:,.0f}", flush=True)
        rows.append(pickle.load(open(f, "rb")))
    df = pd.DataFrame(rows)
    derived.write("backtest_smoke", df)
    s = backtest.summary(df, "real_f", "_f", backtest.SMOKE_LEVELS)
    for tag in backtest.SMOKE_LEVELS:
        k = s[tag]["kupiec"]
        print(f"VaR{tag}: {k['x']} exceptions in {k['n']} days, expected {k['expected'] * k['n']:.2f}, Kupiec p {k['pvalue']:.3f}")


def collect():
    out = shard_dir()
    res = [pickle.load(open(f, "rb")) for f in sorted(out.glob("*.pkl"))]
    day = pd.DataFrame([r for r, _ in res])
    fac = pd.concat([f for _, f in res], ignore_index=True)
    derived.write("backtest", day)
    derived.write("backtest_factor", fac)
    print(f"{len(day)} days ({int(day.full.sum())} full), {len(fac)} factor rows stored")
    w = day[day.full]
    for tag, name, d in (("_f", "full engine, window days", w), ("_p", "proxy, window days", w), ("_p", "proxy, all days", day)):
        s = backtest.summary(d, f"real{tag}", tag)
        print(f"\n{name}: {len(d)} days")
        for lv in ("99", "975"):
            k = s[lv]["kupiec"]
            print(f"  {lv}: {k['x']} exceptions, expected {k['expected'] * k['n']:.1f} (rate {k['expected']:.4f}), Kupiec p {k['pvalue']:.3f}; "
                  f"against nominal p {s[lv]['kupiec_nominal']['pvalue']:.3f}; Christoffersen p {s[lv]['christoffersen']['pvalue']:.3f}")
        print(f"  Acerbi-Szekely Z2 at 97.5: {s['as975']:+.3f}")
    print("\nproxy minus full on the window (SEK):")
    for c in ("es975", "var99", "real"):
        d = (w[f"{c}_p"] - w[f"{c}_f"])
        print(f"  {c}: mean {d.mean():,.0f}, mean abs {d.abs().mean():,.0f}, relative to the full mean {d.mean() / w[f'{c}_f'].mean():+.1%}")
    ft = backtest.factor_table(fac)
    print(f"\nper factor: {len(ft)} factors, {int((ft.p_lo < 0.05).sum())} below and {int((ft.p_hi < 0.05).sum())} above the 5% Kupiec line (expect about {0.05 * len(ft):.0f} of each)")


if __name__ == "__main__":
    main()
