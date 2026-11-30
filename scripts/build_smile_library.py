"""Extract the real smile shapes the generator uses -> config/real_smiles/spx_smiles.parquet.

Source: raw end-of-day SPX option chains in a data folder given on the command line: <data>/chains (one row per
quote date, expiry and strike with call and put bid/ask), and the put-call-parity forward F and discount factor D
per quote date and expiry (<data>/derived/spx_forwards.parquet, read off the same quotes). No model is
fitted: every smile is the market's own quotes.

Per quote date and expiry:
- out-of-the-money mid quotes: puts below F, calls at or above; a wing stops at the first strike, going
  outwards, with a zero bid (the usual cut for far quotes that only show the minimum tick);
- Black implied vol from the mid, mid / D on the forward F; w = vol^2 T (total variance);
- ATM total variance theta = w at k = ln(K/F) = 0, linear between the two quotes around it;
- the smile in ATM standard deviations y = k / sqrt(theta): s(y) = w / theta, linear in k between quotes,
  sampled every 0.1 on Y (NaN outside the quoted range, whose ends y_lo, y_hi are kept).

Only what the generator needs is kept:
- the last N_DAYS SPX trading days (the synthetic market has 1,305 business days; the generator maps them in
  order, so the last synthetic day uses the last SPX day, 29 Dec 2023);
- per day, among the clean slices (forward flagged ok, at least N_MIN quotes, ATM inside the quotes, theta
  rising with expiry), only the two that bracket each vendor tenor 1W..2Y (one, when the tenor is outside the
  listed expiries). The generator interpolates linearly in T between the kept slices.

Run once: uv run python scripts/build_smile_library.py <data folder with the raw end-of-day SPX option chains>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

if len(sys.argv) < 2:
    sys.exit("usage: build_smile_library.py <data folder with the raw end-of-day SPX option chains>")
SRC = Path(sys.argv[1])
OUT = Path("config/real_smiles/spx_smiles.parquet")
N_DAYS, N_MIN = 1305, 20
TENORS = np.array([7 / 365, 1 / 12, 2 / 12, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0])   # simulate.VOL_TENORS
Y = np.round(np.arange(-10, 6.0001, 0.1), 1)                                     # storage grid, ATM standard deviations


def black_total_sd(price, F, K, call):
    """Total standard deviation sigma*sqrt(T) from undiscounted OTM prices, by bisection (vectorised)."""
    lo, hi = np.full(len(price), 1e-4), np.full(len(price), 4.0)
    lk = np.log(F / K)
    for _ in range(60):
        v = 0.5 * (lo + hi)
        d1 = lk / v + v / 2
        d2 = d1 - v
        p = np.where(call, F * ndtr(d1) - K * ndtr(d2), K * ndtr(-d2) - F * ndtr(-d1))
        hi = np.where(p > price, v, hi)
        lo = np.where(p > price, lo, v)
    return 0.5 * (lo + hi)


def slices(q, fw):
    """OTM quotes of one month -> one row per (quote_date, expiry): T, theta, y_lo, y_hi, s on Y."""
    q = q.merge(fw, on=["quote_date", "expiry"])
    call = q.strike >= q.F
    bid = np.where(call, q.c_bid, q.p_bid)
    ask = np.where(call, q.c_ask, q.p_ask)
    q = q.assign(call=call, bid=bid, mid=0.5 * (bid + ask))
    q = q[(ask >= bid) | ~(bid > 0)]                          # drop crossed quotes
    q = q.assign(v=black_total_sd(q.mid.values / q.D.values, q.F.values, q.strike.values, q.call.values))
    out = []
    for (day, exp), g in q.groupby(["quote_date", "expiry"], sort=False):
        g = g.sort_values("strike")
        # wings stop at the first zero (or missing) bid going outwards from the forward
        pu = g[~g.call].iloc[::-1]
        pu = pu.iloc[:int(np.argmax(~(pu.bid > 0).values)) if (~(pu.bid > 0)).any() else len(pu)].iloc[::-1]
        ca = g[g.call]
        ca = ca.iloc[:int(np.argmax(~(ca.bid > 0).values)) if (~(ca.bid > 0)).any() else len(ca)]
        g = pd.concat([pu, ca])
        g = g[g.mid > 0]
        if len(g) < N_MIN or not len(pu) or not len(ca):
            continue
        F, T, v = g.F.iloc[0], g["T"].iloc[0], g.v.values
        k, w = np.log(g.strike.values / F), v ** 2
        ok = (v > 2e-4) & (v < 3.99)
        k, w = k[ok], w[ok]
        if len(k) < N_MIN or k[0] >= 0 or k[-1] <= 0:
            continue
        theta = float(np.interp(0.0, k, w))
        y = k / np.sqrt(theta)
        s = np.interp(Y, y, w / theta, left=np.nan, right=np.nan)
        out.append((day, exp, T, theta, y[0], y[-1], len(k), s))
    return out


def main():
    fw = pd.read_parquet(SRC / "derived" / "spx_forwards.parquet")
    fw = fw[fw.ok & (fw["T"] > 2 / 365) & (fw["T"] < 3.0)][["quote_date", "expiry", "T", "F", "D"]]
    days = sorted(fw.quote_date.unique())[-N_DAYS:]
    fw = fw[fw.quote_date.isin(days)]
    cols = ["quote_date", "expiry", "strike", "c_bid", "c_ask", "p_bid", "p_ask"]
    months = sorted({str(d)[:7] for d in days})
    rows = []
    for mth in months:
        f = SRC / "chains" / f"year={mth[:4]}" / f"spx_eod_{mth}.parquet"
        q = pd.read_parquet(f, columns=cols)
        q = q[q.quote_date.isin(days)]
        rows += slices(q, fw)
        print(mth, len(rows), end="\r")
    lib = pd.DataFrame([r[:7] for r in rows], columns=["real_date", "expiry", "T", "theta", "y_lo", "y_hi", "n"])
    S = np.stack([r[7] for r in rows]).astype("float32")
    lib = pd.concat([lib, pd.DataFrame(S, columns=[f"s{y:+.1f}" for y in Y])], axis=1)
    lib = lib.sort_values(["real_date", "T"]).reset_index(drop=True)
    keep = []
    for i, (day, g) in enumerate(lib.groupby("real_date", sort=True)):
        th = g.theta.values
        g = g[th > np.concatenate([[-np.inf], np.maximum.accumulate(th)[:-1]])]   # ATM variance rises with T
        T = g["T"].values
        lo = np.clip(np.searchsorted(T, TENORS, side="right") - 1, 0, len(T) - 1)
        hi = np.clip(np.searchsorted(T, TENORS, side="left"), 0, len(T) - 1)
        keep.append(g.iloc[np.unique(np.concatenate([lo, hi]))].assign(day=i))
    o = pd.concat(keep)
    o["real_date"] = pd.to_datetime(o.real_date)
    o["expiry"] = pd.to_datetime(o.expiry)
    o = o[["day", "real_date", "expiry", "T", "theta", "y_lo", "y_hi", "n"] + [c for c in o if c.startswith("s")]]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    o.reset_index(drop=True).to_parquet(OUT, compression="zstd")
    per = o.groupby("day").size()
    print(f"\n{o.day.nunique()} days {o.real_date.min().date()}..{o.real_date.max().date()}, {len(o)} slices "
          f"({per.min()}-{per.max()} per day), quotes per slice median {o.n.median():.0f}, "
          f"y range median {o.y_lo.median():.1f}..{o.y_hi.median():.1f}, {OUT.stat().st_size/1e6:.2f} MB")


if __name__ == "__main__":
    main()
