"""A Snapshot: every quote one market needs on one day (decisions A2, A3). Every scenario and every sensitivity bump is a Snapshot
(dataclasses.replace on one of these) turned into a Market by the one pure function market.build_market.

load_snapshot(t, as_of) is the point-in-time view (A3): the data as it stood at the end of as_of, a correction published later
not seen. Without as_of it is the final data. Both build the snapshot with make_snapshot on a table window read by read_inputs.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from randr.canonical import io
from randr.canonical import market as canon
from randr.conventions.instruments import SWAPS, BondTerms
from randr.forwards.equity import div_profile

ROOT = Path("data/canonical")
PROFILE_MIN_DAYS = 365                    # the dividend profile of day t is calibrated on the ex-dividend history up to t (A3: no future); with
                                          # less than a year of it the profile is flat, since a missing month would read as "no dividend then"
INDEX_CCY = {"INDEX.SX5E": "EUR", "INDEX.SPX": "USD", "INDEX.OMXS30": "SEK"}
OIS = {"EUR": "EUR.OIS.ESTR", "USD": "USD.OIS.SOFR", "SEK": "SEK.OIS.SWESTR"}
PROJ = {"EUR.IRS.EURIBOR6M": "EUR", "SEK.IRS.STIBOR3M": "SEK"}          # IBOR curve -> the currency whose OIS curve discounts it
MAX_GAP_DAYS = 7                           # a quote older than this many days is not a stale print but missing data


@dataclass(frozen=True)
class BondQuote:
    id: str
    terms: BondTerms
    dirty: float


@dataclass(frozen=True)
class Snapshot:
    date: pd.Timestamp
    par: dict                  # curve_id -> (tenors tuple, par quotes ndarray, decimal), the 5 swap curves
    bonds: tuple               # BondQuote
    spots: dict                # index id -> close
    div_pts: dict              # index id -> Series of implied dividend points indexed by calendar year
    profile: dict              # index id -> 12 monthly shares
    fx: dict                   # pair id -> mid
    vols: dict = field(default_factory=dict)       # index id -> 5 x 25 grid of total variance (repaired); empty before the daily batch fills it
    fixings: dict = field(default_factory=dict)    # rate index id -> last published fixing
    stale: dict = field(default_factory=dict)      # quote name -> the date of the print used, where it is not date

    def bump_par(self, curve_id: str, i: int, size: float) -> "Snapshot":
        """The same day with par quote i of curve_id moved by size (decimal)."""
        ten, v = self.par[curve_id]
        v = np.array(v, float)
        v[i] += size
        return replace(self, par={**self.par, curve_id: (ten, v)})


@lru_cache(maxsize=None)
def bond_terms(root: str = str(ROOT)) -> dict:
    b = io.read_table(Path(root) / "universe" / "terms" / "BOND.parquet")
    return {r.instrument_id: BondTerms(round(r.coupon * 100, 6), pd.Timestamp(r.maturity_date).date(), r.ccy, int(r.coupon_freq),
                                       pd.Timestamp(r.issue_date).date()) for r in b.itertuples()}


@lru_cache(maxsize=None)
def _ex_div(root: str = str(ROOT)) -> dict:
    """index id -> daily ex-dividend points (final data; the first print differs only in the 56 corrected values, none of them a dividend)."""
    ix = canon.load(root, "index_eod", columns=["date", "instrument_id", "dividend_points"])
    return {u: g.sort_values("date").set_index("date").dividend_points for u, g in ix.groupby("instrument_id")}


def profiles(t, as_of=None, root: str = str(ROOT)) -> dict:
    """index id -> 12 monthly dividend shares from the ex-dividend history up to min(t, as_of) (A3): a day never sees its own future."""
    end = pd.Timestamp(t) if as_of is None else min(pd.Timestamp(t), pd.Timestamp(as_of))
    out = {}
    for u, d in _ex_div(root).items():
        d = d[d.index <= end]
        out[u] = div_profile(d.index, d.to_numpy()) if len(d) and (d.index[-1] - d.index[0]).days >= PROFILE_MIN_DAYS else np.full(12, 1 / 12)
    return out


def read_inputs(start, end, as_of=None, root=ROOT) -> dict:
    """The market tables between start and end (all dates when None), as_of-aware."""
    names = ["curve_quotes", "index_eod", "implied_dividends", "bond_eod", "fx_eod", "rate_fixings"]
    return {n: canon.load(root, n, start=start, end=end, as_of=as_of) for n in names}


def _last(df: pd.DataFrame, t: pd.Timestamp, what: str) -> pd.DataFrame:
    d = df.date[df.date <= t]
    if d.empty or (t - d.max()).days > MAX_GAP_DAYS:
        raise LookupError(f"no {what} within {MAX_GAP_DAYS} days before {t:%Y-%m-%d}")
    return df[df.date == d.max()]


def make_snapshot(inp: dict, t, root=ROOT, as_of=None) -> Snapshot:
    t = pd.Timestamp(t).normalize()
    stale = {}
    par = {}
    for cid in SWAPS:
        q = _last(inp["curve_quotes"][inp["curve_quotes"].curve_id == cid], t, cid).sort_values("tenor_years")
        par[cid] = (tuple(q.tenor), q.value.to_numpy(float))
        if q.date.iloc[0] != t:
            stale[cid] = q.date.iloc[0]
    ix = inp["index_eod"]
    spots = {}
    for u, g in ix.groupby("instrument_id"):
        r = _last(g, t, u).iloc[-1]
        spots[u] = float(r.close)
        if r.date != t:
            stale[u] = r.date
    dv = inp["implied_dividends"]
    div_pts = {u: _last(g, t, f"dividends {u}").set_index("year").dividend_points.sort_index() for u, g in dv.groupby("underlying_id")}
    fxs = inp["fx_eod"]
    fxs = fxs[fxs.source == "fxfeed/spot_snapshot"]
    fx = {p: float(_last(g, t, p).mid.iloc[-1]) for p, g in fxs.groupby("instrument_id")}
    be = inp["bond_eod"]
    bt = bond_terms(str(root))
    bonds = []                                          # the last print of each bond (a market closed that day carries its previous print, flagged stale)
    for b, g in be.groupby("instrument_id"):
        if bt[b].maturity <= t.date():                  # redeemed: nothing left to carry
            continue
        try:
            r = _last(g, t, b).iloc[-1]
        except LookupError:
            continue
        bonds.append(BondQuote(b, bt[b], float(r.dirty_price)))
        if r.date != t:
            stale[b] = r.date
    bonds = tuple(bonds)
    fx_ = inp["rate_fixings"]
    fx_ = fx_[fx_.date <= t]
    fixings = {i: float(g.sort_values("date").value.iloc[-1]) for i, g in fx_.groupby("index_id")}
    return Snapshot(t, par, bonds, spots, div_pts, profiles(t, as_of, str(root)), fx, {}, fixings, stale)


def load_snapshot(t, as_of=None, root=ROOT, vols: bool = True) -> Snapshot:
    """The snapshot of day t. as_of: the view at the end of that day (A3): a correction published later is not seen and the vol grid is
    recomputed from the quotes as then seen. Without as_of: the final data and the stored grid (data/derived)."""
    t = pd.Timestamp(t).normalize()
    inp = read_inputs(t - pd.Timedelta(days=MAX_GAP_DAYS + 3), t, as_of, root)
    s = make_snapshot(inp, t, root, as_of)
    if not vols:
        return s
    from . import volgrid                                            # lazy: the vol grid needs the market and the surfaces
    if as_of is None:
        from randr.canonical import derived
        g = derived.read("vol_grid", t, t)
        W = {u: np.array(r.W).reshape(5, -1) for u, r in zip(g.uid, g.itertuples())}
    else:
        vs = canon.load(root, "vol_surface", start=t, end=t, as_of=as_of)
        W = volgrid.grids_for_day(s, vs)
    return replace(s, vols=W)


def par_panel(curve_id: str, start=None, end=None, root=ROOT) -> pd.DataFrame:
    """date x tenor_years, par quotes in decimal."""
    q = canon.load(root, "curve_quotes", start=start, end=end)
    return q[q.curve_id == curve_id].pivot_table(index="date", columns="tenor_years", values="value").sort_index()


def par_quotes(curve_id: str, date, root=ROOT):
    """(tenor_years, quotes) of one curve on one day."""
    q = canon.load(root, "curve_quotes", start=date, end=date)
    q = q[q.curve_id == curve_id].sort_values("tenor_years")
    return q.tenor_years.to_numpy(float), q.value.to_numpy(float)
