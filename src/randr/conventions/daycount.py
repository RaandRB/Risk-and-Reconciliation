"""Day count fractions (A5, A7): ACT/360, ACT/365F, 30/360 (30E/360, Eurobond basis) and ACT/ACT ICMA."""
from __future__ import annotations

import datetime as dt

import numpy as np

BASES = ("ACT/360", "ACT/365F", "30/360", "ACT/ACT ICMA")


def yf(d0: dt.date, d1: dt.date, basis: str, *, ref: tuple[dt.date, dt.date] | None = None, freq: int = 1) -> float:
    """Year fraction from d0 to d1.

    30/360 is the Eurobond basis (30E/360): a day 31 counts as 30 at either end; the end of February is not moved.
    ACT/ACT ICMA needs the reference coupon period ref = (start, end) that contains [d0, d1] and the coupon frequency:
    days(d0, d1) / (freq * days(ref)). A regular full period is exactly 1/freq; a short stub uses the notional regular
    period that ends on its coupon date as ref.
    """
    if basis == "ACT/360":
        return (d1 - d0).days / 360.0
    if basis == "ACT/365F":
        return (d1 - d0).days / 365.0
    if basis == "30/360":
        a, b = min(d0.day, 30), min(d1.day, 30)
        return (360 * (d1.year - d0.year) + 30 * (d1.month - d0.month) + (b - a)) / 360.0
    if basis == "ACT/ACT ICMA":
        if ref is None:
            raise ValueError("ACT/ACT ICMA needs the reference period ref=(start, end)")
        return (d1 - d0).days / (freq * (ref[1] - ref[0]).days)
    raise ValueError(f"unknown basis {basis}")


def times(asof: dt.date, dates) -> np.ndarray:
    """Curve time of each date: ACT/365F from the valuation date (the time axis of every curve)."""
    return np.array([(d - asof).days for d in dates], float) / 365.0
