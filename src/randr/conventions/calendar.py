"""Business-day calendars (moved from marketdata, A5) and date rolling.

Calendar codes: SE (Swedish, exchange closed on Midsummer Eve, Christmas Eve, New Year's Eve), TARGET, US (NYSE),
VENDOR (data vendors: closed on Christmas Day and New Year's Day only). A joint calendar is the codes joined by "+"
("SE+TARGET"): open only when every one of them is open.
"""
from __future__ import annotations

import datetime as dt
from functools import lru_cache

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
    """Holiday sets per calendar code: SE, TARGET, US, VENDOR, and joint codes such as "SE+TARGET"."""

    def __init__(self, start: str, end: str):
        years = range(int(pd.Timestamp(start).year), int(pd.Timestamp(end).year) + 1)
        self.closed = {"SE": _se(years), "TARGET": _target(years), "US": _us(years), "VENDOR": _vendor(years)}

    def _closed(self, code: str) -> set[dt.date]:
        if code not in self.closed:
            self.closed[code] = set().union(*(self.closed[c] for c in code.split("+")))
        return self.closed[code]

    def is_open(self, code: str, day: dt.date) -> bool:
        return day.weekday() < 5 and day not in self._closed(code)

    def get(self, code: str) -> "BusinessCalendar":
        return BusinessCalendar(code, self._closed(code))


def joint(*codes: str) -> str:
    """Code of the joint calendar: a day is a business day only if it is one in every calendar."""
    return "+".join(sorted(set("+".join(codes).split("+"))))


class BusinessCalendar:
    """One (possibly joint) calendar: business days, rolling and business-day arithmetic."""

    def __init__(self, code: str, closed: set[dt.date]):
        self.code, self._c = code, closed

    def is_open(self, d: dt.date) -> bool:
        return d.weekday() < 5 and d not in self._c

    def add(self, d: dt.date, n: int) -> dt.date:
        """n business days after d (n >= 0); n = 0 rolls d forward to a business day."""
        while not self.is_open(d):
            d += dt.timedelta(days=1)
        for _ in range(n):
            d += dt.timedelta(days=1)
            while not self.is_open(d):
                d += dt.timedelta(days=1)
        return d


def adjust(d: dt.date, roll: str, cal: BusinessCalendar) -> dt.date:
    """Roll a date onto a business day. roll: "F" following, "MF" modified following, "P" preceding, "U" unadjusted."""
    if roll == "U" or cal.is_open(d):
        return d
    step = -1 if roll == "P" else 1
    out = d
    while not cal.is_open(out):
        out += dt.timedelta(days=step)
    if roll == "MF" and out.month != d.month:
        out = d
        while not cal.is_open(out):
            out -= dt.timedelta(days=1)
    return out


@lru_cache(maxsize=None)
def calendar(code: str) -> BusinessCalendar:
    """The calendar for a code over 2010 to 2070 (long enough for 30Y swaps quoted at the end of the data)."""
    return _default().get(code)


@lru_cache(maxsize=1)
def _default() -> Calendars:
    return Calendars("2010", "2070")
