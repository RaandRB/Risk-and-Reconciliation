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
# The risk tables depend on everything the revaluation runs (risk.reval imports pricing, scenarios, book and the model packages).
# An entry is a package, or one file of a package ("risk/reval.py"): the P&L matrix depends on the engine, not on the measures read from it.
_RISK = _MODEL + ("book", "pricing", "scenarios", "risk/reval.py")
DEPS.update({t: _RISK for t in ("pnl", "base")})
DEPS["sens"] = _RISK + ("risk/sensitivities.py",)
DEPS.update({t: _RISK + ("risk/backtest.py", "risk/measures.py") for t in ("backtest", "backtest_factor", "backtest_smoke")})       # the daily backtest rows and the per-factor exceptions
DEPS["explain_l1"] = _MODEL + ("book", "pricing", "explain/l1.py", "explain/linking.py")
DEPS["explain_l2"] = _MODEL + ("book", "pricing", "explain/l1.py", "explain/l2.py")
BATCH = ("curves", "zspread", "svi_jw", "vol_grid", "vol_checks")
# Files outside src/randr that change a table without a code change: the locked environment, the stored inputs, the config the pricers and
# the book read. A directory is every file under it; the risk tables also read the batch tables (their bytes, not their key).
_ENV = ("uv.lock",)
INPUTS: dict[str, tuple[str, ...]] = {t: _ENV + ("data/canonical/market", "data/canonical/universe") for t in BATCH}
_RISK_IN = _ENV + ("config/params.yaml", "config/book.yaml", "config/book_rules.yaml") + tuple(f"data/derived/{t}.parquet" for t in BATCH)
INPUTS.update({t: _RISK_IN for t in ("pnl", "base", "sens", "backtest", "backtest_factor", "backtest_smoke", "explain_l1", "explain_l2")})
REPO = SRC.parents[1]


class Stale(RuntimeError):
    """The table was written by other code than the code that depends on it now."""


@lru_cache(maxsize=None)
def code_key(table: str) -> str:
    h = hashlib.sha256()
    for item in sorted(INPUTS.get(table, ())):
        pth = REPO / item
        for f in sorted(pth.rglob("*") if pth.is_dir() else [pth]):
            if f.is_file():
                h.update(f.relative_to(REPO).as_posix().encode())
                h.update(f.read_bytes())
    for pkg in sorted(DEPS[table]):
        for f in sorted([SRC / pkg] if pkg.endswith(".py") else (SRC / pkg).rglob("*.py")):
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
