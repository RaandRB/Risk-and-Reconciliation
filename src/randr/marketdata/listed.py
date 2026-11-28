"""Listed equity index derivatives: contracts with a fixed expiry and strike that age.

The vendor vol surface (volfeed) is a constant-maturity grid: its "1M 100%" point is a different
option every day. Exchanges list real contracts instead. Each product has a fixed expiry calendar
(third Friday, moved back to the previous trading day on an exchange holiday). A new expiry is
introduced the trading day after an expiry, the strike grid follows spot (strikes are added, never
removed) and every contract lives until it settles at intrinsic against the final settlement price.

Prices come from the same latent world as the vendor surface: SSVI total variance interpolated to
each contract's own remaining time, Black prices on the forward, rounded to the exchange tick.
"""
from __future__ import annotations

import datetime as dt
import zlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import ndtr

from .calendars import Calendars
from .simulate import VOL_TENORS, World, ns_zero, ssvi_vol


@dataclass(frozen=True)
class Product:
    underlying: str
    ccy: str
    calendar: str
    opt_exchange: str
    fut_exchange: str
    opt_root: str
    fut_root: str
    opt_multiplier: float
    fut_multiplier: float
    opt_tick: float
    fut_tick: float
    step_near: float      # strike step for expiries within 3 months
    step_far: float


PRODUCTS = {
    "SX5E": Product("SX5E", "EUR", "TARGET", "eurex", "eurex", "OESX", "FESX", 10, 10, 0.1, 1.0, 50, 100),
    "SPX": Product("SPX", "USD", "US", "cboe", "cme", "SPX", "ES", 100, 50, 0.05, 0.25, 50, 100),
    "OMXS30": Product("OMXS30", "SEK", "SE", "nasdaqnordic", "nasdaqnordic", "OMXS30", "OMXS30", 100, 100, 0.01, 0.25, 25, 50),
}
OPT_MONTHLY_AHEAD = 3     # non-quarterly months listed this many expiries ahead
OPT_QUARTERLY_AHEAD = 24  # quarterly (Mar/Jun/Sep/Dec) expiries listed this many months ahead
FUT_QUARTERLY_AHEAD = 9   # futures: the next three quarterlies
MONTH_CODE = "FGHJKMNQUVXZ"


def strike_half_width(T: float) -> float:
    """Strikes are kept listed within spot x (1 +- h)."""
    return 0.15 if T <= 0.25 else 0.25 if T <= 1.0 else 0.40


def third_friday(y: int, m: int) -> dt.date:
    d = dt.date(y, m, 15)
    return d + dt.timedelta(days=(4 - d.weekday()) % 7)


def monthly_expiries(p: Product, cal: Calendars, y0: int, y1: int) -> list[pd.Timestamp]:
    out = []
    for y in range(y0, y1 + 1):
        for m in range(1, 13):
            d = third_friday(y, m)
            while not cal.is_open(p.calendar, d):
                d -= dt.timedelta(days=1)
            out.append(pd.Timestamp(d))
    return out


def _next_open(cal, code, d: pd.Timestamp) -> pd.Timestamp:
    d = d + pd.Timedelta(days=1)
    while not cal.is_open(code, d.date()):
        d += pd.Timedelta(days=1)
    return d


# ------------------------------------------------------------------------------ native symbols
def opt_symbol(p: Product, E: pd.Timestamp, K: float, cp: str) -> str:
    if p.opt_exchange == "eurex":
        return f"{p.opt_root} {E:%b%y}".upper() + f" {K:g} {cp}"
    if p.opt_exchange == "cboe":   # OCC/OSI 21-character symbol
        return f"{p.opt_root:<6}{E:%y%m%d}{cp}{int(round(K * 1000)):08d}"
    # Nasdaq Nordic: root + year digit + month letter (A-L calls, M-X puts) + strike
    letter = chr(ord("A") + E.month - 1 + (12 if cp == "P" else 0))
    return f"{p.opt_root}{E.year % 10}{letter}{K:g}"


def fut_symbol(p: Product, E: pd.Timestamp) -> str:
    if p.fut_exchange == "eurex":
        return f"{p.fut_root} {E:%b%y}".upper()
    if p.fut_exchange == "cme":
        return f"{p.fut_root}{MONTH_CODE[E.month - 1]}{E.year % 10}"
    return f"{p.fut_root}{E.year % 10}{chr(ord('A') + E.month - 1)}"


def synthetic_isin(symbol: str) -> str:
    return f"SE{zlib.crc32(symbol.encode()):010d}"[:12]


# ------------------------------------------------------------------------------ listings
@dataclass
class Listings:
    options: pd.DataFrame   # underlying, expiry, strike, cp, listed (first trading day), symbol
    futures: pd.DataFrame   # underlying, expiry, listed, symbol
    expiry_listed: pd.DataFrame  # underlying, kind, expiry, listed (rule date, may precede the data)


def build_listings(w: World) -> Listings:
    start, end = w.dates[0], w.dates[-1]
    cal = Calendars(str(start.year - 3), str(end.year + 3))
    opts, futs, exps = [], [], []
    for ul, p in PRODUCTS.items():
        spot = w.equity[ul].spot
        trade_days = pd.DatetimeIndex([d for d in w.dates if cal.is_open(p.calendar, d.date())])
        allm = monthly_expiries(p, cal, start.year - 3, end.year + 3)
        for i, E in enumerate(allm):
            quarterly = E.month % 3 == 0
            ahead = OPT_QUARTERLY_AHEAD if quarterly else OPT_MONTHLY_AHEAD
            for kind, h in (("option", ahead), ("future", FUT_QUARTERLY_AHEAD if quarterly else None)):
                if h is None or i - h < 0:
                    continue
                listed = _next_open(cal, p.calendar, allm[i - h])
                if E < start or listed > end:
                    continue
                exps.append(dict(underlying=ul, kind=kind, expiry=E, listed=listed))
                days = trade_days[(trade_days >= listed) & (trade_days <= E)]
                if kind == "future":
                    futs.append(dict(underlying=ul, expiry=E, listed=days[0], symbol=fut_symbol(p, E)))
                    continue
                first: dict[float, pd.Timestamp] = {}
                for d in days:
                    T = (E - d).days / 365.0
                    h_ = strike_half_width(T)
                    step = p.step_near if T <= 0.25 else p.step_far
                    S = spot.loc[d]
                    for K in np.arange(np.ceil(S * (1 - h_) / step) * step, S * (1 + h_) + 1e-9, step):
                        first.setdefault(float(K), d)
                for K, d in first.items():
                    for cp in ("C", "P"):
                        opts.append(dict(underlying=ul, expiry=E, strike=K, cp=cp, listed=d, symbol=opt_symbol(p, E, K, cp)))
    return Listings(pd.DataFrame(opts), pd.DataFrame(futs), pd.DataFrame(exps))


def listings(w: World) -> Listings:
    if getattr(w, "_listings", None) is None:
        w._listings = build_listings(w)
    return w._listings


# ------------------------------------------------------------------------------ prices
def _theta_at(theta_rows: np.ndarray, T: np.ndarray) -> np.ndarray:
    tn = np.array(list(VOL_TENORS.values()))
    out = np.empty(len(T))
    for j, t in enumerate(T):
        if t <= tn[0]:
            out[j] = theta_rows[j, 0] * t / tn[0]
        elif t >= tn[-1]:
            out[j] = theta_rows[j, -1] * t / tn[-1]
        else:
            out[j] = np.interp(t, tn, theta_rows[j])
    return out


def _forward_inputs(w: World, p: Product, days: pd.DatetimeIndex, E: pd.Timestamp):
    idx = w.dates.get_indexer(days)
    T = (E - days).days.values / 365.0
    r_ = w.rates[p.ccy]
    lam = w.params["rates"]["ccy"][p.ccy]["ns_lambda"]
    r = ns_zero(T, r_.b0.values[idx], r_.b1.values[idx], r_.b2.values[idx], lam)
    q = w.params["equity"]["indices"][p.underlying]["div_yield"]
    S = w.equity[p.underlying].spot.values[idx]
    F = S * np.exp((r - q) * T)
    return idx, T, r, S, F


def settlements(w: World, exchange: str) -> pd.DataFrame:
    """Daily settlement records of every listed contract on one exchange, vendor units."""
    L = listings(w)
    rng = np.random.default_rng(zlib.crc32(exchange.encode()))
    rows = []
    for ul, p in PRODUCTS.items():
        if p.opt_exchange == exchange:
            o = L.options[L.options.underlying == ul]
            vol_unit, vol_scale, vol_digits = ("vol_decimal", 1.0, 4) if exchange == "cboe" else ("vol_pct", 100.0, 2)
            for E, g in o.groupby("expiry"):
                days = w.dates[(w.dates >= g.listed.min()) & (w.dates <= E)]
                idx, T, r, S, F = _forward_inputs(w, p, days, E)
                s = w.ssvi[ul]
                theta = _theta_at(s["theta"][idx], np.maximum(T, 1e-6))
                K = g.strike.values[None, :]
                live = days.values[:, None] >= g.listed.values[None, :]
                Tm = np.maximum(T, 1e-6)[:, None]
                k = np.log(K / F[:, None])
                iv = ssvi_vol(theta[:, None], s["rho"][idx][:, None], s["eta"][idx][:, None], s["gamma"], k, Tm)
                iv = iv * (1 + rng.normal(0, 0.0015, iv.shape))
                sd = iv * np.sqrt(Tm)
                d1 = (np.log(F[:, None] / K) + 0.5 * sd ** 2) / sd
                df = np.exp(-r * T)[:, None]
                call = df * (F[:, None] * ndtr(d1) - K * ndtr(d1 - sd))
                put = call - df * (F[:, None] - K)
                is_c = (g.cp.values == "C")[None, :]
                px = np.where(is_c, call, put)
                expiring = (T == 0)[:, None]
                intrinsic = np.where(is_c, np.maximum(S[:, None] - K, 0), np.maximum(K - S[:, None], 0))
                px = np.where(expiring, intrinsic, px)
                settle = np.round(px / p.opt_tick) * p.opt_tick
                settle = np.where(expiring, settle, np.maximum(settle, p.opt_tick))
                has_iv = live & ~expiring & (px >= 2 * p.opt_tick)
                ii, jj = np.nonzero(live)
                rows.append(pd.DataFrame(dict(value_date=days[ii], ticker=g.symbol.values[jj], field="settlement_price",
                                              value=np.round(settle[ii, jj], 4), unit="index_points", currency=p.ccy)))
                ii, jj = np.nonzero(has_iv)
                rows.append(pd.DataFrame(dict(value_date=days[ii], ticker=g.symbol.values[jj], field="implied_vol",
                                              value=np.round(vol_scale * iv[ii, jj], vol_digits), unit=vol_unit, currency=p.ccy)))
        if p.fut_exchange == exchange:
            for _, f in L.futures[L.futures.underlying == ul].iterrows():
                days = w.dates[(w.dates >= f.listed) & (w.dates <= f.expiry)]
                idx, T, r, S, F = _forward_inputs(w, p, days, f.expiry)
                px = np.where(T == 0, S, F * (1 + rng.normal(0, 0.0002, len(F))))
                rows.append(pd.DataFrame(dict(value_date=days, ticker=f.symbol, field="settlement_price",
                                              value=np.round(np.round(px / p.fut_tick) * p.fut_tick, 4),
                                              unit="index_points", currency=p.ccy)))
    return pd.concat(rows, ignore_index=True)


# ------------------------------------------------------------------------------ reference files (exchange-native formats)
def _live_on(df: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Expand contracts to one row per trading day they are live (listed <= d <= expiry)."""
    out = []
    for d in days:
        g = df[(df.listed <= d) & (df.expiry >= d)]
        out.append(g.assign(as_of_date=d))
    return pd.concat(out, ignore_index=True) if out else df.iloc[:0].assign(as_of_date=pd.NaT)


def series_file(w: World, exchange: str, cal: Calendars, cal_code: str) -> pd.DataFrame:
    """The exchange's daily list of tradable series, in its own column layout."""
    L = listings(w)
    days = pd.DatetimeIndex([d for d in w.dates if cal.is_open(cal_code, d.date())])
    parts = []
    for ul, p in PRODUCTS.items():
        o = L.options[(L.options.underlying == ul)] if p.opt_exchange == exchange else L.options.iloc[:0]
        f = L.futures[(L.futures.underlying == ul)] if p.fut_exchange == exchange else L.futures.iloc[:0]
        o, f = _live_on(o, days), _live_on(f, days)
        if exchange == "eurex":
            parts += [pd.DataFrame(dict(as_of_date=o.as_of_date, product_id=p.opt_root, contract_date=o.expiry.dt.strftime("%Y%m").astype(int),
                                        last_trading_day=o.expiry.dt.strftime("%Y-%m-%d"), call_put_flag=o.cp, exercise_price=o.strike,
                                        version_number=0, contract_size=p.opt_multiplier, currency=p.ccy, tick_size=p.opt_tick,
                                        exercise_style="EUROPEAN", settlement_type="CASH", symbol=o.symbol)),
                      pd.DataFrame(dict(as_of_date=f.as_of_date, product_id=p.fut_root, contract_date=f.expiry.dt.strftime("%Y%m").astype(int),
                                        last_trading_day=f.expiry.dt.strftime("%Y-%m-%d"), call_put_flag=None, exercise_price=np.nan,
                                        version_number=0, contract_size=p.fut_multiplier, currency=p.ccy, tick_size=p.fut_tick,
                                        exercise_style=None, settlement_type="CASH", symbol=f.symbol))]
        elif exchange == "cboe":
            parts.append(pd.DataFrame(dict(as_of_date=o.as_of_date, osi_symbol=o.symbol, root=p.opt_root, expiration=o.expiry.dt.date,
                                           put_call=o.cp, strike=o.strike, multiplier=p.opt_multiplier, exercise_style="E",
                                           settlement="PM", min_tick=p.opt_tick)))
        elif exchange == "cme":
            parts.append(pd.DataFrame(dict(as_of_date=f.as_of_date, symbol=f.symbol, product_code=p.fut_root,
                                           contract_month=f.expiry.dt.strftime("%Y-%m"), last_trade_date=f.expiry.dt.date,
                                           contract_unit=p.fut_multiplier, unit_of_measure="USD x index", tick_size=p.fut_tick)))
        elif exchange == "nasdaqnordic":
            parts += [pd.DataFrame(dict(as_of_date=o.as_of_date, symbol=o.symbol, isin=o.symbol.map(synthetic_isin), instrument_type="Option",
                                        underlying=ul, expiration_date=o.expiry.dt.date, strike_price=o.strike,
                                        option_type=o.cp.map({"C": "Call", "P": "Put"}), contract_size=p.opt_multiplier,
                                        currency=p.ccy, exercise="European")),
                      pd.DataFrame(dict(as_of_date=f.as_of_date, symbol=f.symbol, isin=f.symbol.map(synthetic_isin), instrument_type="Future",
                                        underlying=ul, expiration_date=f.expiry.dt.date, strike_price=np.nan, option_type=None,
                                        contract_size=p.fut_multiplier, currency=p.ccy, exercise=None))]
    return pd.concat([x for x in parts if len(x)], ignore_index=True)
