"""Equity forward from implied dividend points (decision C7).

The vendor quotes, per index and calendar year, the index points of dividends it implies. They are spread over the year
with the monthly profile of the index's own ex-dividend history (paid mid-month), discounted on the OIS curve, and taken
off the spot: F(T) = (S - PV_div(T)) / P(0, T). Listed futures are a check on this, never an input.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd


def div_profile(dates, points, end: dt.date | None = None) -> np.ndarray:
    """Share of a calendar year's dividends paid in each month (12 values summing to 1), from the daily ex-dividend points
    up to end (the whole history if None)."""
    d = pd.Series(np.asarray(points, float), index=pd.DatetimeIndex(dates)).fillna(0.0)
    if end is not None:
        d = d[d.index <= pd.Timestamp(end)]
    m = d.groupby(d.index.month).sum().reindex(range(1, 13), fill_value=0.0)
    if m.sum() <= 0:
        return np.full(12, 1 / 12)
    return (m / m.sum()).to_numpy()


def pv_divs(points: pd.Series, profile, ois, T, date) -> np.ndarray:
    """PV of the dividends paid in (date, date + T], T in years, from points (index points per calendar year, indexed by
    year), spread by profile on the 15th of each month and discounted on ois (any object with .df(t))."""
    date = pd.Timestamp(date)
    mid = np.array([[(pd.Timestamp(year=int(y), month=m, day=15) - date).days / 365.25 for m in range(1, 13)] for y in points.index])
    amt = points.to_numpy(float)[:, None] * np.asarray(profile, float)[None, :]
    out = []
    for h in np.atleast_1d(np.asarray(T, float)):
        paid = (mid > 0) & (mid <= h)
        out.append(float((amt[paid] * ois.df(mid[paid])).sum()) if paid.any() else 0.0)
    return np.array(out)


def forward(spot: float, points: pd.Series, profile, ois, T, date) -> np.ndarray:
    """F(T) = (S - PV_div(T)) / P(0, T)."""
    T = np.atleast_1d(np.asarray(T, float))
    return (spot - pv_divs(points, profile, ois, T, date)) / ois.df(T)


def implied_yield(spot: float, points: pd.Series, profile, ois, T, date) -> np.ndarray:
    """The continuous dividend yield q with S e^(-qT) = S - PV_div(T): what a flat-yield forward would need to match."""
    T = np.atleast_1d(np.asarray(T, float))
    return -np.log(1 - pv_divs(points, profile, ois, T, date) / spot) / T
