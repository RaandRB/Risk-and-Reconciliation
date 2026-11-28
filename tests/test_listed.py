"""Listed contracts age: one contract, one id, a falling time to expiry, and settlement at intrinsic."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from randr.canonical import market

OUT = Path("data/canonical")
pytestmark = pytest.mark.skipif(not (OUT / "universe" / "instruments.parquet").exists(), reason="run scripts/build_canonical.py first")


@pytest.fixture(scope="module")
def u():
    return {
        "instruments": pd.read_parquet(OUT / "universe" / "instruments.parquet"),
        "opt": pd.read_parquet(OUT / "universe" / "terms" / "OPT.parquet"),
        "xref": pd.read_parquet(OUT / "universe" / "xref.parquet"),
    }


@pytest.fixture(scope="module")
def eod():
    return market.load(OUT, "option_eod", "2025-01-01", "2026-12-31")


def test_ids_unique_and_readable(u):
    ins = u["instruments"]
    assert ins.instrument_id.is_unique
    opt = ins[ins.type == "OPT"].instrument_id
    assert opt.str.fullmatch(r"OPT\.[A-Z0-9]+\.\d{8}\.[CP]\.\d+(\.\d+)?").all()


def test_each_source_symbol_maps_to_one_instrument_at_a_time(u):
    x = u["xref"]
    dup = x.groupby(["source", "symbol", "valid_from"]).instrument_id.nunique()
    assert (dup == 1).all()


def test_a_contract_ages_rather_than_rolls(eod, u):
    """One fixed-expiry contract is observed on many consecutive days, with its expiry unchanged."""
    t = u["opt"].drop_duplicates("instrument_id", keep="last").set_index("instrument_id")
    counts = eod.groupby("instrument_id").size()
    iid = counts.idxmax()
    s = eod[eod.instrument_id == iid].sort_values("date")
    assert len(s) > 60
    exp = pd.Timestamp(t.loc[iid, "expiry"])
    T = (exp - pd.to_datetime(s.date)).dt.days
    assert (T.diff().dropna() < 0).all()   # time to expiry strictly falls


def test_options_settle_at_intrinsic_on_expiry(eod, u):
    t = u["opt"].drop_duplicates("instrument_id", keep="last").set_index("instrument_id")
    ix = market.load(OUT, "index_eod", "2025-01-01", "2026-12-31")
    last = eod.join(t[["expiry", "strike", "cp", "underlying_id", "tick_size"]], on="instrument_id")
    last = last[pd.to_datetime(last.date) == pd.to_datetime(last.expiry)]
    assert len(last) > 100
    last = last.merge(ix[["date", "instrument_id", "close"]].rename(columns={"instrument_id": "underlying_id"}), on=["date", "underlying_id"])
    intrinsic = (last.close - last.strike).where(last.cp == "C", last.strike - last.close).clip(lower=0)
    assert ((last.settle_price - intrinsic).abs() <= last.tick_size + 1e-9).mean() > 0.995


def test_expired_contracts_stop_quoting(eod, u):
    t = u["opt"].drop_duplicates("instrument_id", keep="last").set_index("instrument_id")
    e = eod.join(t.expiry, on="instrument_id")
    assert (pd.to_datetime(e.date) <= pd.to_datetime(e.expiry)).all()
