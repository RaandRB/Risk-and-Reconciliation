"""Publication + quirks + raw ingestion.

publish(): applies each dataset's publication calendar, holiday behaviour and lag.
apply_quirks(): injects real-world defects (missing files, stale values, fat fingers,
late corrections) and logs each one to the generator truth.
write_raw(): the ingester - stamps source/dataset/ingested_at/batch_id and writes
data/raw/<source>/<dataset>/as_of_date=YYYY-MM-DD/part-<batch>.parquet without
changing any vendor value or unit.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .vendors import Dataset, local_calendar_for

RAW_COLUMNS = ["as_of_date", "value_date", "quote_time", "source", "dataset", "ticker", "field", "tenor", "strike",
               "value", "unit", "currency", "ingested_at", "batch_id"]
KEY = ["value_date", "ticker", "field", "tenor", "strike"]


def publish(ds: Dataset, df: pd.DataFrame, cal) -> pd.DataFrame:
    df = df.copy()
    for c in ("tenor", "strike"):
        if c not in df:
            df[c] = None
    df["value_date"] = pd.to_datetime(df["value_date"])
    days = pd.DatetimeIndex(sorted(df.value_date.unique()))
    open_pub = np.array([cal.is_open(ds.calendar, d.date()) for d in days])
    if ds.holiday_mode == "stale":
        lc = local_calendar_for(ds, df)
        df["_lc"] = lc.values
        out = []
        for code, g in df.groupby("_lc"):
            local_open = {d: cal.is_open(code, d.date()) for d in days}
            g = g.sort_values("value_date")
            closed = g.value_date.map(local_open) == False  # noqa: E712
            g.loc[closed, "value"] = np.nan
            g["value"] = g.groupby(["ticker", "field", "tenor", "strike"], dropna=False)["value"].ffill()
            out.append(g)
        df = pd.concat(out).drop(columns="_lc").dropna(subset=["value"])
    if ds.lag_days == 0:
        keep = set(days[open_pub])
        df = df[df.value_date.isin(keep)]
        df["as_of_date"] = df.value_date
    else:
        # fixings: value date must be a fixing day; published on the next open day
        fix_days = days[open_pub]
        nxt = {d: fix_days[i + 1] for i, d in enumerate(fix_days[:-1])}
        df = df[df.value_date.isin(nxt.keys())]
        df["as_of_date"] = df.value_date.map(nxt)
    return df


def _quote_times(ds: Dataset, dates: pd.Series, rng) -> tuple[pd.Series, pd.Series]:
    u = pd.DatetimeIndex(sorted(dates.unique()))
    local = (u + pd.to_timedelta(ds.publish_time + ":00")).tz_localize(ds.tz)
    qt = pd.Series(local.map(lambda t: t.isoformat()), index=u)
    lag = pd.to_timedelta(rng.integers(3, 45, len(u)), unit="min")
    ing = pd.Series((local.tz_convert("UTC") + lag).tz_localize(None), index=u)
    return dates.map(qt), dates.map(ing)


def apply_quirks(ds: Dataset, df: pd.DataFrame, q: dict, rng, log: list) -> pd.DataFrame:
    tag = f"{ds.source}/{ds.dataset}"
    df = df.sort_values(["as_of_date"] + [k for k in KEY if df[k].notna().any()]).reset_index(drop=True)
    df["_corr"] = False
    # 1) missing deliveries (whole file never arrived)
    days = df.as_of_date.unique()
    miss = rng.choice(days, size=min(rng.poisson(q["missing_days"]), len(days)), replace=False)
    for d in miss:
        log.append(dict(dataset=tag, kind="missing_day", as_of_date=pd.Timestamp(d), ticker=None, detail="delivery missing"))
    df = df[~df.as_of_date.isin(miss)].reset_index(drop=True)
    # 2) random stale: value repeats the previous published value of the same series
    grp = df.groupby(["ticker", "field", "tenor", "strike"], dropna=False)["value"]
    prev = grp.shift(1)
    stale = (rng.uniform(size=len(df)) < q["random_stale_prob"]) & prev.notna() & (prev != df.value)
    for i in np.where(stale)[0]:
        log.append(dict(dataset=tag, kind="stale", as_of_date=df.as_of_date[i], ticker=df.ticker[i],
                        detail=f"{df.field[i]} {df.tenor[i] or ''} {df.strike[i] or ''}: {df.value[i]} -> {prev[i]}"))
    df.loc[stale, "value"] = prev[stale]
    # 3) fat-finger outliers (never corrected by the vendor)
    outlier_rows = set()
    for i in rng.choice(len(df), size=rng.poisson(q["outliers"]), replace=False):
        outlier_rows.add(int(i))
        v = df.value[i]
        kind = rng.choice(["x10", "div10", "sign", "digits"])
        nv = {"x10": v * 10, "div10": v / 10, "sign": -v,
              "digits": float(str(v).replace(".", "")[:1] + "." + str(v).replace(".", "")[1:]) if v != 0 else 1.0}[kind]
        if kind == "digits" and np.isclose(nv, v):
            nv = v * 1.1
        log.append(dict(dataset=tag, kind=f"outlier_{kind}", as_of_date=df.as_of_date[i], ticker=df.ticker[i],
                        detail=f"{df.field[i]} {df.tenor[i] or ''} {df.strike[i] or ''}: {v} -> {nv}"))
        df.loc[i, "value"] = nv
    # 4) late corrections: first print wrong, corrected 1-3 days later with a new batch
    corr_rows = []
    for i in rng.choice(len(df), size=rng.poisson(q["corrections"]), replace=False):
        v = df.value[i]
        bad = v * (1 + rng.choice([-1, 1]) * rng.uniform(0.002, 0.02)) if v != 0 else 0.01
        bad = round(bad, 6)
        row = df.loc[i].copy()
        row["_corr"] = True
        row["_delay"] = int(rng.integers(1, 4))
        if int(i) in outlier_rows:         # the vendor never corrects a fat finger: a "correction" would publish the outlier as the right value (draws kept, so other rows are unchanged)
            continue
        corr_rows.append(row)
        log.append(dict(dataset=tag, kind="late_correction", as_of_date=df.as_of_date[i], ticker=df.ticker[i],
                        detail=f"{df.field[i]} {df.tenor[i] or ''} {df.strike[i] or ''}: first print {bad}, corrected to {v}"))
        df.loc[i, "value"] = bad
    if corr_rows:
        df = pd.concat([df, pd.DataFrame(corr_rows)], ignore_index=True)
    return df


def write_reference(rd, df: pd.DataFrame, root: Path, rng) -> int:
    """Reference files keep the source's own columns; the ingester only adds lineage columns."""
    df = df.copy()
    days = pd.DatetimeIndex(sorted(df.as_of_date.unique()))
    local = (days + pd.to_timedelta(rd.publish_time + ":00")).tz_localize(rd.tz).tz_convert("UTC")
    ing = pd.Series(local + pd.to_timedelta(rng.integers(2, 30, len(days)), unit="min"), index=days)
    base = root / rd.source / rd.dataset
    n = 0
    for d, g in df.groupby("as_of_date"):
        batch = f"{rd.source}-{rd.dataset}-{d:%Y%m%d}-001"
        g = g.assign(as_of_date=d.date(), ingested_at=ing[d], batch_id=batch, source=rd.source, dataset=rd.dataset)
        p = base / f"as_of_date={d.date().isoformat()}"
        p.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pandas(g, preserve_index=False), p / f"part-{batch}.parquet", compression="zstd")
        n += 1
    return n


def write_raw(ds: Dataset, df: pd.DataFrame, root: Path, rng) -> int:
    qt, ing = _quote_times(ds, df.as_of_date, rng)
    df = df.assign(quote_time=qt.values, ingested_at=ing.values, source=ds.source, dataset=ds.dataset)
    if "_delay" in df:
        delay = df["_delay"].fillna(0).astype(int)
        df.loc[df._corr, "ingested_at"] = df.loc[df._corr, "ingested_at"] + pd.to_timedelta(delay[df._corr] * 24 * 60 + 17, unit="min")
    df["batch_id"] = (ds.source + "-" + ds.dataset + "-" + df.as_of_date.dt.strftime("%Y%m%d")
                      + np.where(df._corr, "-c01", "-001"))
    df["strike"] = df["strike"].astype("float64")
    df["tenor"] = df["tenor"].astype("string")
    df["as_of_date"] = df.as_of_date.dt.date
    df["value_date"] = df.value_date.dt.date
    schema = pa.schema([("as_of_date", pa.date32()), ("value_date", pa.date32()), ("quote_time", pa.string()),
                        ("source", pa.string()), ("dataset", pa.string()), ("ticker", pa.string()),
                        ("field", pa.string()), ("tenor", pa.string()), ("strike", pa.float64()),
                        ("value", pa.float64()), ("unit", pa.string()), ("currency", pa.string()),
                        ("ingested_at", pa.timestamp("ms", tz="UTC")), ("batch_id", pa.string())])
    df["ingested_at"] = pd.to_datetime(df.ingested_at).dt.tz_localize("UTC")
    n = 0
    base = root / ds.source / ds.dataset
    for (d, batch), g in df.groupby(["as_of_date", "batch_id"]):
        p = base / f"as_of_date={d.isoformat()}"
        p.mkdir(parents=True, exist_ok=True)
        t = pa.Table.from_pandas(g[RAW_COLUMNS], schema=schema, preserve_index=False)
        pq.write_table(t, p / f"part-{batch}.parquet", compression="zstd")
        n += 1
    return n
