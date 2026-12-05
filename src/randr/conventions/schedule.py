"""Schedules (A7): dates backward from maturity with a short front stub, rolled by a business-day convention."""
from __future__ import annotations

import calendar as _cal
import datetime as dt
import re
from dataclasses import dataclass

from .calendar import BusinessCalendar, adjust


def add_months(d: dt.date, n: int) -> dt.date:
    """Same day n months later, clipped to the month's last day (31 Jan + 1M = 28 or 29 Feb). No end-of-month rule."""
    y, m = divmod(d.month - 1 + n, 12)
    y, m = d.year + y, m + 1
    return dt.date(y, m, min(d.day, _cal.monthrange(y, m)[1]))


def tenor_months(tenor: str) -> int | None:
    """Months in a tenor string ("18M" -> 18, "2Y" -> 24); None for a tenor in weeks or days."""
    n, u = _parse(tenor)
    return {"M": n, "Y": 12 * n}.get(u)


def tenor_end(start: dt.date, tenor: str) -> dt.date:
    """Unadjusted end date of a tenor from start: weeks and days in calendar days, months and years by add_months."""
    n, u = _parse(tenor)
    if u in ("D", "W"):
        return start + dt.timedelta(days=n * (7 if u == "W" else 1))
    return add_months(start, n * (12 if u == "Y" else 1))


def _parse(tenor: str) -> tuple[int, str]:
    m = re.fullmatch(r"(\d+)([DWMY])", tenor.strip().upper())
    if not m:
        raise ValueError(f"bad tenor {tenor!r}")
    return int(m.group(1)), m.group(2)


@dataclass(frozen=True)
class Schedule:
    unadjusted: tuple[dt.date, ...]   # period boundaries, start first
    adjusted: tuple[dt.date, ...]     # the same rolled onto business days (start and end included)

    @property
    def periods(self):
        return list(zip(self.adjusted[:-1], self.adjusted[1:]))


def schedule(start: dt.date, end: dt.date, freq_months: int | None, cal: BusinessCalendar, roll: str = "MF",
             stub: str = "short_front") -> Schedule:
    """Period dates from start to end. Dates are generated backward from the unadjusted end, end - k * freq_months for
    k = 1, 2, ...; the first period (start to the first generated date) is a short stub when the tenor is not a whole
    number of periods. freq_months None gives one period. Each date is counted from end, not from the date before it,
    so a 31st does not drift to the 28th."""
    if stub != "short_front":
        raise ValueError("only short front stubs (A7)")
    dates = [end]
    if freq_months:
        k = 1
        while (d := add_months(end, -k * freq_months)) > start:
            dates.append(d)
            k += 1
    dates.append(start)
    un = tuple(reversed(dates))
    return Schedule(un, tuple(adjust(d, roll, cal) for d in un))
