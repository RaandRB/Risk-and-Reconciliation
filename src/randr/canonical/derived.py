"""The data/derived store (decision A4): one parquet table per object, written and read only here.

Each table carries a hash of the code it depends on (DEPS: the packages under src/randr whose edit changes the table) in its
file metadata, and read() refuses a mismatch with Stale: a table computed by other code is never silently used. The hash covers
only the packages a table depends on, so editing risk or pricing never forces the five-year daily batch to rerun.
canonical (the raw-to-canonical code) is data access, not a model: it is left out of every dependency list and a change to
the data is a rebuild (`build_derived.py --rebuild`).
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path("data/derived")
SRC = Path(__file__).resolve().parents[1]                 # src/randr

# The batch lives in market, which builds on every model package below it, so every table depends on the same set (tests/test_derived.py
# checks this against the import graph). A new table with a narrower closure lists only that.
_MODEL = ("conventions", "curves", "forwards", "market", "surfaces")
DEPS: dict[str, tuple[str, ...]] = {t: _MODEL for t in ("curves", "zspread", "svi_jw", "vol_grid", "vol_checks")}


class Stale(RuntimeError):
    """The table was written by other code than the code that depends on it now."""


@lru_cache(maxsize=None)
def code_key(table: str) -> str:
    h = hashlib.sha256()
    for pkg in sorted(DEPS[table]):
        for f in sorted((SRC / pkg).rglob("*.py")):
            h.update(f.relative_to(SRC).as_posix().encode())
            h.update(f.read_bytes())
    return h.hexdigest()[:16]


def path(table: str, root: Path = ROOT) -> Path:
    return Path(root) / f"{table}.parquet"


def write(table: str, df: pd.DataFrame, key: str | None = None, root: Path = ROOT) -> int:
    t = pa.Table.from_pandas(df, preserve_index=False)
    t = t.replace_schema_metadata({**(t.schema.metadata or {}), b"code_key": (key or code_key(table)).encode()})
    p = path(table, root)
    p.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(t, p, compression="zstd")
    return len(df)


def stored_key(table: str, root: Path = ROOT) -> str | None:
    p = path(table, root)
    if not p.exists():
        return None
    return (pq.read_schema(p).metadata or {}).get(b"code_key", b"").decode() or None


def current(table: str, root: Path = ROOT) -> bool:
    """True when the table exists and was written by the code that depends on it now."""
    return stored_key(table, root) == code_key(table)


def read(table: str, start=None, end=None, key: str | None = None, root: Path = ROOT) -> pd.DataFrame:
    got = stored_key(table, root)
    if got is None:
        raise FileNotFoundError(f"{path(table, root)}: run scripts/build_derived.py")
    if got != (key or code_key(table)):
        raise Stale(f"{table}: written by code {got}, the code now is {key or code_key(table)}; rerun scripts/build_derived.py")
    df = pq.read_table(path(table, root)).to_pandas()
    if "date" in df:
        d = pd.to_datetime(df.date)
        if start is not None:
            df = df[d >= pd.Timestamp(start)]
            d = d[df.index]
        if end is not None:
            df = df[d <= pd.Timestamp(end)]
    return df.reset_index(drop=True)


def dates(table: str, root: Path = ROOT) -> set[pd.Timestamp]:
    """The dates already stored (empty if the table is missing or stale): a batch computes only the others."""
    if not current(table, root):
        return set()
    return set(pd.to_datetime(pq.read_table(path(table, root), columns=["date"]).to_pandas().date))
