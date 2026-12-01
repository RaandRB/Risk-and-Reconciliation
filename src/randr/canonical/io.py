"""Parquet I/O for canonical tables, with Arrow schemas derived from the registry's Terms."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .contracts import Term

ARROW = {"string": pa.string(), "float64": pa.float64(), "int64": pa.int64(), "date": pa.date32(), "bool": pa.bool_(),
         "list<string>": pa.list_(pa.string()), "list<float64>": pa.list_(pa.float64())}


def schema(terms: tuple[Term, ...] | list[Term]) -> pa.Schema:
    return pa.schema([pa.field(t.name, ARROW[t.dtype], nullable=not t.required) for t in terms])


def coerce(df: pd.DataFrame, terms) -> pd.DataFrame:
    df = df.copy()
    for t in terms:
        if t.name not in df:
            if t.required:
                raise ValueError(f"missing required column {t.name}")
            df[t.name] = None
        if t.dtype == "date":
            df[t.name] = pd.to_datetime(df[t.name]).dt.date
        if t.required and df[t.name].isna().any():
            raise ValueError(f"required column {t.name} has {int(df[t.name].isna().sum())} nulls")
    return df[[t.name for t in terms]]


def write_table(df: pd.DataFrame, terms, path: Path, partition_by_year: str | None = None) -> int:
    """One file per table, or one file per calendar year of the given date column (data/.../year=YYYY/part-0.parquet)."""
    df = coerce(df, terms)
    sch = schema(terms)
    if partition_by_year is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pandas(df, schema=sch, preserve_index=False), path, compression="zstd")
        return 1
    if path.exists():
        import shutil
        shutil.rmtree(path)
    years = pd.to_datetime(df[partition_by_year]).dt.year
    for y, g in df.groupby(years.values):
        p = path / f"year={y}"
        p.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pandas(g, schema=sch, preserve_index=False), p / "part-0.parquet", compression="zstd")
    return years.nunique()


def read_table(path: Path, columns=None, filters=None) -> pd.DataFrame:
    import pyarrow.dataset as pads
    ds = pads.dataset(path, format="parquet", partitioning="hive" if path.is_dir() else None)
    t = ds.to_table(columns=columns, filter=filters)
    df = t.to_pandas()
    return df.drop(columns=["year"], errors="ignore") if path.is_dir() else df     # a hive year is a partition artefact; a file's own year column is data
