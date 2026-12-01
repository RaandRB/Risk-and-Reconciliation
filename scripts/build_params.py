"""Fit the model parameters that are held fixed in scenarios and write config/params.yaml (decided P4: the basket correlation; P3: Bergomi).

    uv run python scripts/build_params.py

Bergomi (P3): the shape (k1, k2, theta, rho12) once, on the fitted surfaces' ATM total variance (data/derived svi_jw) before the book's inception,
a nu per index with it; then nu and rho_sv at each month end on the last 1000 days (all the days there are, at least 500, before the first
full window). A month-end estimate is used from the next day (pricing.bergomi.load_bergomi). Needs data/derived current.

Correlation: 250-day EWMA (decay 1 - 2/251) of daily log returns of the SEK-converted indices up to the book's inception date,
made positive semi-definite by eigenvalue clipping and rescaled to a unit diagonal. Point in time: nothing after inception is read."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from randr.canonical import derived
from randr.canonical import market as canon
from randr.pricing import bergomi_fit as bf

IDS = ["INDEX.SX5E", "INDEX.SPX", "INDEX.OMXS30"]
CCY = {"INDEX.SX5E": "FX.EURSEK", "INDEX.SPX": "FX.USDSEK", "INDEX.OMXS30": None}
WINDOW = 250


def ewma_corr(r: np.ndarray, window: int = WINDOW) -> np.ndarray:
    lam = 1 - 2 / (window + 1)
    r = r[-window:]
    w = lam ** np.arange(len(r))[::-1]
    w /= w.sum()
    cov = (r * w[:, None]).T @ r
    d = np.sqrt(np.diag(cov))
    c = cov / np.outer(d, d)
    ev, V = np.linalg.eigh(c)
    c = (V * np.clip(ev, 1e-8, None)) @ V.T                       # eigenvalue clipping
    d = np.sqrt(np.diag(c))
    return c / np.outer(d, d)


def bergomi(t0: pd.Timestamp) -> dict:
    d = derived.read("svi_jw")
    Ts = np.sort(d["T"].unique())
    th = {u: g.pivot(index="date", columns="T", values="v").sort_index() * Ts for u, g in d.groupby("uid")}
    ix = canon.load("data/canonical", "index_eod", start=pd.Timestamp("2021-01-01"), end=th[IDS[0]].index.max(), as_of=th[IDS[0]].index.max())
    close = ix.pivot_table(index="date", columns="instrument_id", values="close").sort_index()
    pre = [u for u in IDS]
    sh, nus = bf.shape([th[u][th[u].index < t0].values for u in pre], Ts)
    monthly = {}
    for u in IDS:
        x, ret = th[u], np.log(close[u].reindex(th[u].index)).diff().values
        rows = []
        for me in pd.date_range(t0 - pd.offsets.MonthEnd(1), x.index.max(), freq="ME"):
            n = int((x.index <= me).sum())
            if n < 500:
                continue
            sl = slice(max(n - 1000, 0), n)
            nu, rsv = bf.nu_rho(x.values[sl], Ts, ret[sl], sh)
            rows.append(dict(asof=str(me.date()), nu=round(nu, 4), rho_sv=round(rsv, 4), days=int(sl.stop - sl.start)))
        monthly[u] = rows
    return {"shape": {**{k: round(v, 5) for k, v in sh.items()}, "nu_at_shape": {u: round(v, 4) for u, v in zip(pre, nus)}, "asof": str(t0.date())}, "monthly": monthly}


def main():
    t0 = pd.Timestamp(yaml.safe_load(Path('config/book_rules.yaml').read_text())['inception'])
    start = t0 - pd.Timedelta(days=500)
    ix = canon.load("data/canonical", "index_eod", start=start, end=t0, as_of=t0)
    close = ix.pivot_table(index="date", columns="instrument_id", values="close").sort_index()
    fx = canon.load("data/canonical", "fx_eod", start=start, end=t0, as_of=t0)
    fx = fx[fx.source == "fxfeed/spot_snapshot"].pivot_table(index="date", columns="instrument_id", values="mid").sort_index().ffill()
    eur = fx["FX.EURSEK"] if "FX.EURSEK" in fx else fx["FX.EURUSD"] * fx["FX.USDSEK"]
    sek = pd.DataFrame({"INDEX.SX5E": close["INDEX.SX5E"] * eur.reindex(close.index).ffill(),
                        "INDEX.SPX": close["INDEX.SPX"] * fx["FX.USDSEK"].reindex(close.index).ffill(),
                        "INDEX.OMXS30": close["INDEX.OMXS30"]}).dropna()
    r = np.log(sek[IDS]).diff().dropna().to_numpy()
    c = ewma_corr(r)
    out = {"basket_corr": {"ids": IDS, "matrix": [[round(float(x), 6) for x in row] for row in c], "asof": str(t0.date()), "window": WINDOW}}
    out["bergomi"] = bergomi(t0)
    Path("config/params.yaml").write_text(yaml.safe_dump(out, sort_keys=False))
    print(np.round(c, 3))


if __name__ == "__main__":
    main()
