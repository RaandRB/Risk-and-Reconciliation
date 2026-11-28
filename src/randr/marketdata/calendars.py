"""Business-day calendars for the markets and sources used by the generator."""
from __future__ import annotations

import datetime as dt

import holidays
import pandas as pd
from dateutil.easter import easter


def _se(years: range) -> set[dt.date]:
    out = set(holidays.SE(years=years, include_sundays=False).keys())
    for y in years:
        out |= {dt.date(y, 12, 24), dt.date(y, 12, 31)}
        # Midsummer Eve: the Friday between 19 and 25 June (exchange closed)
        for d in range(19, 26):
            day = dt.date(y, 6, d)
            if day.weekday() == 4:
                out.add(day)
    return out


def _target(years: range) -> set[dt.date]:
    out = set()
    for y in years:
        e = easter(y)
        out |= {dt.date(y, 1, 1), e - dt.timedelta(days=2), e + dt.timedelta(days=1),
                dt.date(y, 5, 1), dt.date(y, 12, 25), dt.date(y, 12, 26)}
    return out


def _us(years: range) -> set[dt.date]:
    return set(holidays.financial_holidays("NYSE", years=years).keys())


def _vendor(years: range) -> set[dt.date]:
    # Global data vendors only close on Christmas Day and New Year's Day.
    return {d for y in years for d in (dt.date(y, 12, 25), dt.date(y, 1, 1))}


class Calendars:
    """Holiday sets per calendar code: SE, TARGET, US, VENDOR."""

    def __init__(self, start: str, end: str):
        years = range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1)
        self.closed = {"SE": _se(years), "TARGET": _target(years), "US": _us(years), "VENDOR": _vendor(years)}

    def is_open(self, code: str, day: dt.date) -> bool:
        return day.weekday() < 5 and day not in self.closed[code]
