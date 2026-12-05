"""Read the raw parquet layer the way a downstream consumer would.

load(): all files of a dataset, every batch, untouched.
latest(): one row per key - the latest ingested_at wins (late corrections applied).
checks: missing deliveries vs the publication calendar, corrections, suspected
outliers (spike-and-revert on robust z) and stale values. Nothing here reads the
generator truth.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as pads

KEY = ["value_date", "ticker", "field", "tenor", "strike"]
SERIES = ["ticker", "field", "tenor", "strike"]


def datasets(root: Path) -> list[tuple[str, str]]:
    return sorted((p.parent.name, p.name) for p in root.glob("*/*") if p.is_dir())


def load(root: Path, source: str, dataset: str) -> pd.DataFrame:
    ds = pads.dataset(root / source / dataset, format="parquet", partitioning=None)
    df = ds.to_table().to_pandas()
    df["as_of_date"] = pd.to_datetime(df.as_of_date)
    df["value_date"] = pd.to_datetime(df.value_date)
    df["tenor"] = df.tenor.astype(object).where(df.tenor.notna(), "")
    df["strike"] = df.strike.fillna(-1.0)
    return df


def latest(df: pd.DataFrame, first: bool = False) -> pd.DataFrame:
    """The final print per key (the latest ingested wins), or with first=True the first print (before any correction)."""
    return (df.sort_values("ingested_at").drop_duplicates(KEY, keep="first" if first else "last")
            .sort_values(["value_date"] + SERIES).reset_index(drop=True))


def corrections(df: pd.DataFrame) -> pd.DataFrame:
    dup = df[df.duplicated(KEY, keep=False)].sort_values("ingested_at")
    if dup.empty:
        return pd.DataFrame(columns=KEY + ["first_print", "corrected", "first_ingested", "corrected_ingested"])
    g = dup.groupby(KEY, dropna=False)
    out = g.agg(first_print=("value", "first"), corrected=("value", "last"),
                first_ingested=("ingested_at", "first"), corrected_ingested=("ingested_at", "last")).reset_index()
    return out


def missing_days(df: pd.DataFrame, cal, cal_code: str) -> list[pd.Timestamp]:
    have = set(df.as_of_date.unique())
    rng = pd.bdate_range(df.as_of_date.min(), df.as_of_date.max())
    return [d for d in rng if cal.is_open(cal_code, d.date()) and d not in have]


def outliers(cur: pd.DataFrame, z: float = 12.0) -> pd.DataFrame:
    """Spike-and-revert: |change| is extreme vs the series' own MAD and the next change undoes it."""
    cur = cur.sort_values(SERIES + ["value_date"])
    g = cur.groupby(SERIES, dropna=False)["value"]
    d1 = g.diff()
    d2 = -g.diff(-1)  # next change
    mad = d1.abs().groupby([cur[c] for c in SERIES], dropna=False).transform("median") * 1.4826
    # MAD floor, the largest of: 1.4826*median|change|; 0.2% of the series' median level (a spike must then be at least
    # 12 x 0.2% = 2.4% of the level, well below the smallest fat finger, ~10%, but above quote noise in quiet series);
    # and one tick (smallest non-zero move, capped at 1% of level), so step series such as policy rates (MAD 0)
    # are scored against their rounding tick rather than their step size.
    level = cur.value.abs().groupby([cur[c] for c in SERIES], dropna=False).transform("median")
    nz = d1.abs().where(d1.abs() > 0)
    tick = nz.groupby([cur[c] for c in SERIES], dropna=False).transform("min").fillna(0)
    tick = np.minimum(tick, 1e-2 * level)  # rounding tick, but not the step size of step series
    mad = np.maximum(np.maximum(mad, 2e-3 * level + 1e-9), tick)
    score = d1.abs() / mad
    flag = (score > z) & (np.sign(d1) == -np.sign(d2)) & (d2.abs() > 0.5 * d1.abs())
    out = cur[flag].copy()
    out["prev"] = (cur.value - d1)[flag]
    out["score"] = score[flag]
    return out


def repeats(cur: pd.DataFrame) -> pd.DataFrame:
    """Every observation, sorted per series, with 'same' = value identical to the previous observation."""
    cur = cur.sort_values(SERIES + ["value_date"]).copy()
    cur["same"] = cur.groupby(SERIES, dropna=False)["value"].diff() == 0
    return cur


def stale(rep: pd.DataFrame, exclude: np.ndarray | None = None, min_move_share: float = 0.99) -> pd.DataFrame:
    """Repeats in series that otherwise move on >= 99% of days; 'exclude' rows (e.g. local holidays)
    are left out of both the share and the result."""
    keep = np.ones(len(rep), bool) if exclude is None else ~exclude
    r = rep[keep]
    share = (~r.same).groupby([r[c] for c in SERIES], dropna=False).transform("mean")
    return r[r.same & (share >= min_move_share)]
