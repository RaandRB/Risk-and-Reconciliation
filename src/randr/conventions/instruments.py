"""Quoted instruments and their conventions (decided A7), and how each quote is defined.

The generator (marketdata) prices its quotes with these definitions and the curve fit (curves) inverts them, so a fitted
curve can differ from the generator's only through interpolation between pillars.

Time axis: every cash flow date becomes a curve time, ACT/365F from the valuation date (daycount.times).
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .calendar import adjust, calendar
from .daycount import times, yf
from .schedule import add_months, schedule, tenor_end, tenor_months

CCY_CALENDAR = {"SEK": "SE", "EUR": "TARGET", "USD": "US"}


@dataclass(frozen=True)
class Leg:
    freq_months: int        # payment frequency in months
    basis: str              # day count of the accrual


@dataclass(frozen=True)
class SwapConv:
    ccy: str
    calendar: str
    spot_lag: int           # business days from trade date to start
    fixed: Leg
    float: Leg
    pay_lag: int            # business days from accrual end to payment
    roll: str = "MF"
    single_below_1y: bool = False   # OIS under one year: one period, paid at maturity


OIS = {ccy: SwapConv(ccy, CCY_CALENDAR[ccy], 2, Leg(12, "ACT/360"), Leg(12, "ACT/360"), pay_lag=2, single_below_1y=True)
       for ccy in ("EUR", "USD", "SEK")}
SWAPS = {
    "EUR.OIS.ESTR": OIS["EUR"], "USD.OIS.SOFR": OIS["USD"], "SEK.OIS.SWESTR": OIS["SEK"],
    "EUR.IRS.EURIBOR6M": SwapConv("EUR", "TARGET", 2, Leg(12, "30/360"), Leg(6, "ACT/360"), pay_lag=0),
    "SEK.IRS.STIBOR3M": SwapConv("SEK", "SE", 2, Leg(12, "30/360"), Leg(3, "ACT/360"), pay_lag=0),
}
BOND_BASIS = "ACT/ACT ICMA"


@dataclass(frozen=True)
class SwapLegs:
    """One quoted swap on one valuation date, as curve times. Fixed leg: accruals a, payment times tp.
    Float leg: accrual start ts and end te, accrual tau, payment times fp."""
    tenor: str
    start: dt.date
    end: dt.date
    a: np.ndarray
    tp: np.ndarray
    ts: np.ndarray
    te: np.ndarray
    tau: np.ndarray
    fp: np.ndarray

    @property
    def pillar(self) -> float:
        """Curve time of the last accrual end: the pillar this quote fixes."""
        return float(self.te[-1])


@lru_cache(maxsize=200_000)
def swap_legs(asof: dt.date, tenor: str, conv: SwapConv) -> SwapLegs:
    """The quote's legs on asof (cached: the generator and every fit of the day ask for the same ones)."""
    cal = calendar(conv.calendar)
    start = cal.add(asof, conv.spot_lag)
    end_u = tenor_end(start, tenor)
    months = tenor_months(tenor)
    single = conv.single_below_1y and (months is None or months < 12)

    def leg(freq):
        s = schedule(start, end_u, None if single else freq, cal, conv.roll)
        per = s.periods
        pay = [cal.add(e, conv.pay_lag) for _, e in per]
        return per, pay

    fper, fpay = leg(conv.fixed.freq_months)
    lper, lpay = leg(conv.float.freq_months)
    a = np.array([yf(s, e, conv.fixed.basis) for s, e in fper])
    tau = np.array([yf(s, e, conv.float.basis) for s, e in lper])
    return SwapLegs(tenor, start, fper[-1][1], a, times(asof, fpay), times(asof, [s for s, _ in lper]),
                    times(asof, [e for _, e in lper]), tau, times(asof, lpay))


def swap_par(legs: SwapLegs, disc, proj=None) -> float:
    """Par rate: float leg PV over the fixed annuity. disc and proj have .df(t); proj defaults to disc (OIS).
    Float leg: sum (P_proj(ts)/P_proj(te) - 1) P_disc(fp): compounded overnight for OIS, the simple IBOR forward times
    its accrual for an IBOR swap; the two are the same expression."""
    proj = proj or disc
    flt = ((proj.df(legs.ts) / proj.df(legs.te) - 1) * disc.df(legs.fp)).sum()
    return float(flt / (legs.a * disc.df(legs.tp)).sum())


# ------------------------------------------------------------------ government bonds
@dataclass(frozen=True)
class BondTerms:
    coupon: float           # % per year of 100 nominal
    maturity: dt.date
    ccy: str
    freq: int = 1
    issue: dt.date | None = None


@dataclass(frozen=True)
class BondFlows:
    t: np.ndarray           # curve times of the remaining payments
    amount: np.ndarray      # per 100 nominal
    accrued: float          # per 100 nominal on the valuation date


def bond_flows(terms: BondTerms, asof: dt.date) -> BondFlows:
    """Remaining cash flows and accrued interest on asof. Coupon dates are unadjusted, backward from maturity
    (short front stub from issue); payments roll following on the currency calendar; accrual ACT/ACT ICMA, so a
    regular coupon is coupon / freq. The bond is valued on asof itself (no settlement lag). A coupon whose date is
    asof has been paid."""
    m = 12 // terms.freq
    cal = calendar(CCY_CALENDAR[terms.ccy])
    if terms.issue is not None:
        first = terms.issue
    else:                                                  # a coupon date at least one period before asof
        months = 12 * (terms.maturity.year - asof.year) + terms.maturity.month - asof.month
        first = add_months(terms.maturity, -m * (months // m + 2))
    un = schedule(first, terms.maturity, m, cal).unadjusted
    c = terms.coupon / terms.freq
    flows, accrued = [], 0.0
    for i, (s, e) in enumerate(zip(un[:-1], un[1:])):
        k = len(un) - 2 - i                                # periods between this one and maturity
        ref = (add_months(terms.maturity, -m * (k + 1)), add_months(terms.maturity, -m * k))   # the regular period ending on e, counted from maturity like the schedule (no end-of-month drift)
        amt = c * terms.freq * yf(s, e, BOND_BASIS, ref=ref, freq=terms.freq)
        if s <= asof < e:
            accrued = c * terms.freq * yf(s, asof, BOND_BASIS, ref=ref, freq=terms.freq)
        if e > asof:
            flows.append((adjust(e, "F", cal), amt))
    flows[-1] = (flows[-1][0], flows[-1][1] + 100.0)
    return BondFlows(times(asof, [d for d, _ in flows]), np.array([a for _, a in flows]), accrued)


# ------------------------------------------------------------------ interest rate swaps
def irs_periods(terms: dict):
    """Fixed and floating accrual periods of the swap from its effective date, on the currency's calendar."""
    cal = calendar(CCY_CALENDAR[terms["ccy"]])
    fix = schedule(terms["effective_date"], terms["maturity_date"], 12 // terms["fixed_freq"], cal, "MF").periods
    flt = schedule(terms["effective_date"], terms["maturity_date"], 12 // terms["float_freq"], cal, "MF").periods
    return cal, fix, flt
