"""The simple pricers: bond, IRS, listed option, barrier (benchmark), index holding. Each value(terms, market, state, ctx) is in the instrument's currency
(per unit of quantity: pricing.book multiplies by the position's quantity and converts to SEK)."""
from __future__ import annotations

import datetime as dt

import numpy as np

from randr.conventions.calendar import calendar
from randr.conventions.daycount import times, yf
from randr.conventions.instruments import BondTerms
from randr.conventions.schedule import schedule
from randr.curves.bonds import bond_cashflows, dirty

from .black import black
from .closed import down_in_put_daily

IBOR = {"RATE.STIBOR.3M": "SEK.IRS.STIBOR3M", "RATE.EURIBOR.6M": "EUR.IRS.EURIBOR6M"}
CAL = {"SEK": "SE", "EUR": "TARGET", "USD": "US"}


def df1(curve, T) -> float:
    """Discount factor at one time as a float."""
    return float(np.atleast_1d(curve.df(np.atleast_1d(float(T))))[0])


def iv1(surface, K, T) -> float:
    return float(np.ravel(surface.iv(K, T))[0])


def T_of(market, d: dt.date) -> float:
    return float(times(market.date.date(), [d])[0])


def bond(terms, market, state, ctx) -> float:
    """Dirty price per 100 nominal at the market's Z-spread for this bond (the Z-spread is the bond's own risk factor, C5)."""
    bt = BondTerms(terms["coupon"] * 100, terms["maturity_date"], terms["ccy"], terms.get("coupon_freq", 1), terms.get("issue_date"))
    return dirty(bond_cashflows(bt, market.date.date()), market.ois(terms["ccy"]), market.z[terms["id"]])


def irs_periods(terms):
    """Fixed and floating accrual periods of the swap from its effective date, on the currency's calendar."""
    cal = calendar(CAL[terms["ccy"]])
    fix = schedule(terms["effective_date"], terms["maturity_date"], 12 // terms["fixed_freq"], cal, "MF").periods
    flt = schedule(terms["effective_date"], terms["maturity_date"], 12 // terms["float_freq"], cal, "MF").periods
    return cal, fix, flt


def irs(terms, market, state, ctx) -> float:
    """Multi-curve (B3): fixed leg and floating leg discounted on the OIS curve; floating coupons projected off the IBOR curve, and the period in
    progress at its fixing (state.fixings). Value to the payer of fixed when pay_fixed, per the notional."""
    d0 = market.date.date()
    ccy = terms["ccy"]
    disc = market.ois(ccy)
    proj = market.curve(IBOR[terms["float_index_id"]])
    cal, fix, flt = irs_periods(terms)
    fixed = sum(terms["fixed_rate"] * yf(s, e, terms["fixed_day_count"]) * df1(disc, times(d0, [e])[0]) for s, e in fix if e > d0)
    fl = 0.0
    for s, e in flt:
        if e <= d0:
            continue
        pay = df1(disc, times(d0, [e])[0])
        tau = yf(s, e, "ACT/360")
        if s < d0:                                                 # in progress: the rate fixed at the start of the period
            fx = state.fixings[terms["float_index_id"]]
            rate = float(fx.loc[:np.datetime64(s)].iloc[-1]) + terms["float_spread"]
            fl += tau * rate * pay
        else:
            ps, pe = df1(proj, times(d0, [s])[0]), df1(proj, times(d0, [e])[0])
            fl += (ps / pe - 1 + tau * terms["float_spread"]) * pay
    v = terms["notional"] * (fl - fixed)
    return v if terms["pay_fixed"] else -v


def irs_par(terms, market, state, ctx) -> float:
    """The fixed rate that makes the swap worth zero today (the rule that sets a new trade's rate)."""
    t0 = dict(terms, fixed_rate=0.0)
    d0 = market.date.date()
    _, fix, _ = irs_periods(terms)
    annuity = sum(yf(s, e, terms["fixed_day_count"]) * df1(market.ois(terms["ccy"]), times(d0, [e])[0]) for s, e in fix if e > d0)
    flt = irs(dict(t0, pay_fixed=True), market, state, ctx) / terms["notional"]
    return float(flt / annuity)


def option(terms, market, state, ctx) -> float:
    """Listed European option per contract: Black at the surface's vol at the strike (the vol the generator's smile gives at that strike)."""
    u, T = terms["underlying_id"], T_of(market, terms["expiry"])
    if T <= 0:
        return 0.0
    K = terms["strike"]
    F = float(market.index_fwd(u, [T])[0])
    sig = iv1(market.surfaces[u], K, T)
    return float(terms["multiplier"] * black(F, K, sig, T, df1(market.ois(terms["ccy"]), T), terms["cp"]))


def barrier(terms, market, state, ctx, pid=None) -> float:
    """Down-and-in put per unit of quantity (index points), in the instrument's currency: Reiner-Rubinstein with the BGK shift at the surface's vol at the
    strike (flat vol: the benchmark part 4's SLV replaces). Once knocked in it is a vanilla put."""
    u, T = terms["underlying_id"], T_of(market, terms["expiry"])
    if T <= 0:
        return 0.0
    K, H = terms["strike"], terms["barrier"]
    S = market.snap.spots[u]
    sig = iv1(market.surfaces[u], K, T)
    ois = market.ois(terms["ccy"])
    r = -np.log(df1(ois, T)) / T
    F = float(market.index_fwd(u, [T])[0])
    q = r - np.log(F / S) / T
    if state.knocked.get(terms["id"], False):
        return terms["quantity"] * float(black(F, K, sig, T, df1(ois, T), "P"))
    return terms["quantity"] * down_in_put_daily(S, K, H, sig, T, r, q)
