"""Generate the synthetic 5-year market data set once.

    uv run python scripts/generate_market_data.py [--config config/generator.yaml] [--out data]

1. draw parameters from the configured ranges (seeded)
2. simulate the latent world
3. each mock vendor publishes its datasets (own calendar, units, timing)
4. quirks are injected, the ingester writes raw parquet
5. truth (params, latent state, quirk log, event report) goes to data/_generator_truth/
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from randr.conventions.calendar import Calendars
from randr.marketdata.ingest import apply_quirks, publish, write_raw, write_reference
from randr.marketdata.listed import listings, series_file
from randr.marketdata.params import draw
from randr.marketdata.simulate import CCYS, INDICES, VOL_TENORS, simulate
from randr.marketdata.vendors import DATASETS, REFERENCE_DATASETS


def save_truth(w, quirk_log, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    (out / "params.json").write_text(json.dumps(w.params, indent=2, default=float))
    eq = pd.concat({k: v for k, v in w.equity.items()}, names=["index", "date"]).reset_index()
    eq.to_parquet(out / "equity.parquet")
    rt = pd.concat({k: v for k, v in w.rates.items()}, names=["ccy", "date"]).reset_index()
    rt.to_parquet(out / "rates.parquet")
    pd.concat(w.meetings, names=["ccy", "i"]).reset_index().drop(columns="i").to_parquet(out / "policy_meetings.parquet")
    w.fx.rename_axis("date").reset_index().to_parquet(out / "fx.parquet")
    w.bonds.to_parquet(out / "bonds.parquet")
    rows = []
    for nm, s in w.vol.items():
        for j, ten in enumerate(VOL_TENORS):
            rows.append(pd.DataFrame(dict(date=w.dates, index=nm, tenor=ten, T=VOL_TENORS[ten], theta=s["theta"][:, j],
                                          shape_date=w.shapes.real_date)))
    pd.concat(rows).to_parquet(out / "vol_atm.parquet")   # with config/real_smiles: the true surface (smiles.py)
    pd.DataFrame(dict(date=w.dates, stress=w.stress)).to_parquet(out / "stress.parquet")
    pd.DataFrame(quirk_log).to_parquet(out / "quirk_log.parquet")
    L = listings(w)
    L.options.to_parquet(out / "listed_options.parquet")
    L.futures.to_parquet(out / "listed_futures.parquet")


def event_report(w) -> str:
    """Post-generation report of what the dynamics produced (nothing was scripted)."""
    lines = ["# Generator event report", "", f"Window {w.dates[0].date()} .. {w.dates[-1].date()}, {len(w.dates)} weekdays", ""]
    lines += ["## Equity", "", "| index | start | end | max drawdown | trough date | worst day | vol min / median / max | jump days |",
              "|---|---|---|---|---|---|---|---|"]
    for nm, e in w.equity.items():
        s = e.spot
        dd = s / s.cummax() - 1
        r = np.log(s).diff()
        vol = np.sqrt(e["var"])
        lines.append(f"| {nm} | {s.iloc[0]:.0f} | {s.iloc[-1]:.0f} | {dd.min():.1%} | {dd.idxmin().date()} | "
                     f"{r.min():.1%} ({r.idxmin().date()}) | {vol.min():.0%} / {vol.median():.0%} / {vol.max():.0%} | {(e.jump != 0).sum()} |")
    lines += ["", "## Policy rates", "", "| ccy | start | end | min | max | hikes | cuts |", "|---|---|---|---|---|---|---|"]
    for c in CCYS:
        r, m = w.rates[c], w.meetings[c]
        lines.append(f"| {c} | {r.policy.iloc[0]:.2%} | {r.policy.iloc[-1]:.2%} | {r.policy.min():.2%} | {r.policy.max():.2%} | "
                     f"{(m.change > 0).sum()} | {(m.change < 0).sum()} |")
    neg = {c: int((w.rates[c].on_rate < 0).sum()) for c in CCYS}
    inv = {c: int(((w.ois_zero(c, [10])[:, 0] - w.ois_zero(c, [2])[:, 0]) < 0).sum()) for c in CCYS}
    lines += ["", f"Days with negative overnight rate: {neg}", f"Days with inverted 2s10s OIS: {inv}", ""]
    lines += ["## FX", "", "| pair | start | end | min | max |", "|---|---|---|---|---|"]
    for p in w.fx:
        s = w.fx[p]
        lines.append(f"| {p} | {s.iloc[0]:.4f} | {s.iloc[-1]:.4f} | {s.min():.4f} | {s.max():.4f} |")
    lines += ["", f"High-stress days (stress > 0.5): {(w.stress > 0.5).sum()}", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/generator.yaml")
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    rng = np.random.default_rng(cfg["seed"])
    p = draw(cfg, rng)
    cal = Calendars(p["start"], p["end"])
    t0 = time.time()
    w = simulate(p, cal, rng)
    print(f"simulated world in {time.time() - t0:.1f}s")
    out = Path(a.out)
    raw = out / "raw"
    if raw.exists():
        shutil.rmtree(raw)
    qrng = np.random.default_rng(cfg["seed"] + 1)
    log: list = []
    for ds in DATASETS:
        t = time.time()
        df = publish(ds, ds.build(w), cal)
        df = apply_quirks(ds, df, p["quirks"], qrng, log)
        n = write_raw(ds, df, raw, qrng)
        print(f"  {ds.source}/{ds.dataset}: {len(df):,} records, {n:,} files ({time.time() - t:.1f}s)")
    for rd in REFERENCE_DATASETS:
        t = time.time()
        df = series_file(w, rd.exchange, cal, rd.calendar)
        n = write_reference(rd, df, raw, qrng)
        print(f"  {rd.source}/{rd.dataset}: {len(df):,} series-days, {n:,} files ({time.time() - t:.1f}s)")
    save_truth(w, log, out / "_generator_truth")
    rep = event_report(w)
    (out / "_generator_truth" / "event_report.md").write_text(rep)
    print(rep)


if __name__ == "__main__":
    main()
