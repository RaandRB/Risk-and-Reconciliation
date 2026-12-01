"""Mock vendor sources.

Each dataset turns the latent world into the records a real vendor would publish:
its own tickers, units (percent, vol points, price per 100, index points, FX quotes),
rounding, publication calendar, publication time zone and lag. Real-world defects are
injected afterwards by quirks.apply_quirks().
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from .simulate import CCY_CAL, INDEX_CAL, MONEYNESS, VOL_TENORS, World, smile_vol, BONDS
from randr.conventions.instruments import SWAPS, swap_legs, swap_par

OIS_TENORS = {"1W": 7 / 360, "1M": 1 / 12, "3M": 0.25, "6M": 0.5, "9M": 0.75, "1Y": 1, "18M": 1.5, "2Y": 2,
              "3Y": 3, "4Y": 4, "5Y": 5, "7Y": 7, "10Y": 10, "12Y": 12, "15Y": 15, "20Y": 20, "30Y": 30}
IBOR_SWAP_TENORS = {k: v for k, v in OIS_TENORS.items() if v >= 1}


@dataclass
class Dataset:
    source: str
    dataset: str
    calendar: str               # publication calendar
    holiday_mode: str           # 'skip' (nothing published) or 'stale' (vendor republishes last local value)
    local_calendar: str | None  # market whose holidays make 'stale' values
    tz: str
    publish_time: str           # local HH:MM when the file lands
    build: Callable[[World], pd.DataFrame]
    lag_days: int = 0           # publication date = value date + lag business days (fixings published T+1)


def _long(dates, ticker, field, values, unit, ccy, digits, **extra):
    df = pd.DataFrame(dict(value_date=dates, ticker=ticker, field=field, value=np.round(np.asarray(values, float), digits),
                           unit=unit, currency=ccy))
    for k, v in extra.items():
        df[k] = v
    return df


OIS_IDS = {"SEK": "SEK.OIS.SWESTR", "EUR": "EUR.OIS.ESTR", "USD": "USD.OIS.SOFR"}
IBOR_IDS = {"SEK": "SEK.IRS.STIBOR3M", "EUR": "EUR.IRS.EURIBOR6M"}


def _par_ois(w: World, ccy: str, tenors: dict) -> dict:
    """OIS par rates on the quoted instruments' real schedules (A7), priced off the true NS curve of each day."""
    conv = SWAPS[OIS_IDS[ccy]]
    out = {name: np.empty(len(w.dates)) for name in tenors}
    for i, d in enumerate(w.dates):
        c = w.ois_curve(ccy, i)
        for name in tenors:
            out[name][i] = swap_par(swap_legs(d.date(), name, conv), c)
    return out


def _par_ibor(w: World, ccy: str) -> dict:
    """IBOR swap par rates (A7): the float leg pays the OIS simple forward of its own accrual (ACT/360) plus the true
    basis at the accrual end; discounted on OIS."""
    conv = SWAPS[IBOR_IDS[ccy]]
    out = {name: np.empty(len(w.dates)) for name in IBOR_SWAP_TENORS}
    for i, d in enumerate(w.dates):
        c = w.ois_curve(ccy, i)
        for name in IBOR_SWAP_TENORS:
            l = swap_legs(d.date(), name, conv)
            flt = ((c.df(l.ts) / c.df(l.te) - 1) + l.tau * w.basis_at(ccy, i, l.te)) * c.df(l.fp)
            out[name][i] = flt.sum() / (l.a * c.df(l.tp)).sum()
    return out


def _par_govt(w: World, ccy: str, T: float, freq: int) -> np.ndarray:
    if T <= 1:
        z = w.govt_zero(ccy, [T])[:, 0]
        return (np.exp(z * T) - 1) / T
    pay = np.arange(1 / freq, T + 1e-9, 1 / freq)
    df = np.exp(-w.govt_zero(ccy, pay) * pay)
    return freq * (1 - df[:, -1]) / df.sum(axis=1)


# ---------------------------------------------------------------------------- builders
def b_policy_sek(w):
    return _long(w.dates, "RIKSBANK_POLICY", "rate", 100 * w.rates["SEK"].policy, "pct", "SEK", 2)


def b_policy_eur(w):
    dfr = w.rates["EUR"].policy.values
    mro_spread = np.where(w.dates < pd.Timestamp("2024-09-18"), 0.0050, 0.0015)
    return pd.concat([_long(w.dates, "ECB_DFR", "rate", 100 * dfr, "pct", "EUR", 2),
                      _long(w.dates, "ECB_MRO", "rate", 100 * (dfr + mro_spread), "pct", "EUR", 2),
                      _long(w.dates, "ECB_MLF", "rate", 100 * (dfr + mro_spread + 0.0025), "pct", "EUR", 2)])


def b_policy_usd(w):
    mid = w.rates["USD"].policy.values
    lo = np.maximum(mid - 0.00125, 0.0)
    return pd.concat([_long(w.dates, "FFTR", "lower", 100 * lo, "pct", "USD", 2),
                      _long(w.dates, "FFTR", "upper", 100 * (lo + 0.0025), "pct", "USD", 2)])


def b_overnight(ccy, ticker, digits):
    def f(w):
        return _long(w.dates, ticker, "fixing", 100 * w.rates[ccy].on_rate, "pct", ccy, digits)
    return f


def b_ibor(ccy, ticker, tenors):
    def f(w):
        rows = []
        for name, (T, add_bp) in tenors.items():
            z = w.ois_zero(ccy, [T])[:, 0]
            simple = (np.exp(z * T) - 1) / T
            rows.append(_long(w.dates, f"{ticker}{name}", "fixing", 100 * (simple + w.ibor_basis(ccy, [T])[:, 0] + add_bp / 1e4),
                              "pct", ccy, 3, tenor=name))
        return pd.concat(rows)
    return f


def b_ois_swaps(w):
    rows = []
    for ccy, ticker in (("SEK", "SEK_SWESTR_OIS"), ("EUR", "EUR_ESTR_OIS"), ("USD", "USD_SOFR_OIS")):
        for name, v in _par_ois(w, ccy, OIS_TENORS).items():
            rows.append(_long(w.dates, f"{ticker}_{name}", "mid", 100 * v, "pct", ccy, 4, tenor=name))
    return pd.concat(rows)


def b_ibor_swaps(w):
    rows = []
    for ccy, ticker in (("SEK", "SEK_IRS_3M"), ("EUR", "EUR_IRS_6M")):
        for name, v in _par_ibor(w, ccy).items():
            rows.append(_long(w.dates, f"{ticker}_{name}", "mid", 100 * v, "pct", ccy, 4, tenor=name))
    return pd.concat(rows)


def b_sek_govt(w):
    rows = [_long(w.dates, f"SE_TBILL_{n}", "yield", 100 * _par_govt(w, "SEK", T, 1), "pct", "SEK", 3, tenor=n)
            for n, T in (("3M", 0.25), ("6M", 0.5))]
    rows += [_long(w.dates, f"SE_GVB_{n}Y", "yield", 100 * _par_govt(w, "SEK", n, 1), "pct", "SEK", 3, tenor=f"{n}Y")
             for n in (2, 5, 7, 10)]
    return pd.concat(rows)


def b_eur_govt(w):
    tn = {"3M": 0.25, "6M": 0.5, "1Y": 1, "2Y": 2, "3Y": 3, "5Y": 5, "7Y": 7, "10Y": 10, "15Y": 15, "20Y": 20, "30Y": 30}
    z = w.govt_zero("EUR", list(tn.values()))
    return pd.concat([_long(w.dates, f"YC_AAA_SR_{n}", "spot_rate", 100 * z[:, i], "pct", "EUR", 6, tenor=n)
                      for i, n in enumerate(tn)])


def b_ust(w):
    tn = {"1 Mo": 1 / 12, "3 Mo": 0.25, "6 Mo": 0.5, "1 Yr": 1, "2 Yr": 2, "3 Yr": 3, "5 Yr": 5, "7 Yr": 7,
          "10 Yr": 10, "20 Yr": 20, "30 Yr": 30}
    # USD govt curve = OIS curve - swap spread (USD has no ibor_basis; spreads drawn for USD)
    return pd.concat([_long(w.dates, n, "par_yield", 100 * _par_govt(w, "USD", T, 2), "pct", "USD", 2, tenor=n)
                      for n, T in tn.items()])


def b_index(name, digits=2):
    def f(w):
        e = w.equity[name]
        return _long(w.dates, name, "close", e.spot, "index_points", {"SX5E": "EUR", "SPX": "USD", "OMXS30": "SEK"}[name], digits)
    return f


def b_index_divs(name):
    def f(w):
        e = w.equity[name]
        df = _long(w.dates, name, "dividend_points", e.div_points, "index_points",
                   {"SX5E": "EUR", "SPX": "USD", "OMXS30": "SEK"}[name], 4)
        return df
    return f


def b_vol_surface(w):
    rows = []
    rng = np.random.default_rng(7)
    for nm, ccy in (("SX5E", "EUR"), ("SPX", "USD"), ("OMXS30", "SEK")):
        s = w.vol[nm]
        q = w.params["equity"]["indices"][nm]["div_yield"]
        n = len(w.dates)
        for j, (ten, T) in enumerate(VOL_TENORS.items()):
            r = w.ois_zero(ccy, [T])[:, 0]
            k = np.log(np.array(MONEYNESS) / 100)[None, :] - ((r - q) * T)[:, None]
            ivs = smile_vol(w, np.arange(n), s["theta"][:, j], k, np.full(n, T))
            for c, m in enumerate(MONEYNESS):
                iv = ivs[:, c] * (1 + rng.normal(0, 0.004, n))  # quote noise (contributor dispersion)
                rows.append(_long(w.dates, nm, "implied_vol", 100 * iv, "vol_pct", ccy, 2, tenor=ten, strike=float(m)))
    return pd.concat(rows)


def b_implied_divs(w):
    d = w.implied_divs
    ccy = {"SX5E": "EUR", "SPX": "USD", "OMXS30": "SEK"}
    return pd.DataFrame(dict(value_date=d.date, ticker=d["index"], field="dividend_points", value=d.points.round(2),
                             unit="index_points", currency=d["index"].map(ccy), tenor=d.year.astype(str)))


def b_fx_spot(w):
    rows = []
    spread = {"EURSEK": 0.0015, "EURUSD": 0.00004, "USDSEK": 0.0020}
    digits = {"EURSEK": 4, "EURUSD": 5, "USDSEK": 4}
    rng = np.random.default_rng(11)
    for pair in ("EURSEK", "EURUSD", "USDSEK"):
        mid = w.fx[pair].values * (1 + rng.normal(0, 0.00003, len(w.dates)))  # independent snapshot noise per cross
        sp = spread[pair] * (1 + 2 * w.stress)
        ccy = pair[3:]
        rows += [_long(w.dates, pair, "bid", mid - sp / 2, "fx_quote", ccy, digits[pair]),
                 _long(w.dates, pair, "ask", mid + sp / 2, "fx_quote", ccy, digits[pair]),
                 _long(w.dates, pair, "mid", mid, "fx_quote", ccy, digits[pair] + 1)]
    return pd.concat(rows)


def b_ecb_fx(w):
    rng = np.random.default_rng(13)
    rows = []
    for pair in ("EURSEK", "EURUSD"):
        v = w.fx[pair].values * np.exp(rng.normal(0, 0.0007, len(w.dates)))  # 14:15 fix vs 15:00 snapshot
        rows.append(_long(w.dates, pair[3:], "reference_rate", v, "fx_quote", pair[3:], 4))
    return pd.concat(rows)


def b_bond_prices(w):
    b = w.bonds
    return pd.concat([
        pd.DataFrame(dict(value_date=b.date, ticker=b.bond, field="clean_price", value=b.clean.round(3),
                          unit="price_per_100", currency=b.ccy)),
        pd.DataFrame(dict(value_date=b.date, ticker=b.bond, field="accrued", value=b.accrued.round(5),
                          unit="price_per_100", currency=b.ccy)),
    ])


def b_bond_reference(w):
    """Static data, republished daily for every live issue (as vendors do), numeric fields only."""
    rows = []
    for bid, ccy, cpn, mat, iss in BONDS:
        live = (w.dates >= pd.Timestamp(iss)) & (w.dates < pd.Timestamp(mat))
        d = w.dates[live]
        if len(d) == 0:
            continue
        mat_n = int(pd.Timestamp(mat).strftime("%Y%m%d"))
        iss_n = int(pd.Timestamp(iss).strftime("%Y%m%d"))
        rows += [_long(d, bid, "coupon", np.full(len(d), cpn), "pct", ccy, 3),
                 _long(d, bid, "maturity_yyyymmdd", np.full(len(d), mat_n), "date", ccy, 0),
                 _long(d, bid, "issue_yyyymmdd", np.full(len(d), iss_n), "date", ccy, 0),
                 _long(d, bid, "coupon_freq", np.full(len(d), 1.0), "per_year", ccy, 0)]
    return pd.concat(rows)


STIBOR = {"TN": (2 / 360, -5.0), "1W": (7 / 360, -3.0), "1M": (1 / 12, -1.0), "3M": (0.25, 0.0), "6M": (0.5, 6.0)}
EURIBOR = {"1W": (7 / 360, -8.0), "1M": (1 / 12, -5.0), "3M": (0.25, 0.0), "6M": (0.5, 10.0), "12M": (1.0, 22.0)}

DATASETS = [
    Dataset("riksbank", "policy_rate", "SE", "skip", None, "Europe/Stockholm", "09:30", b_policy_sek),
    Dataset("riksbank", "swestr", "SE", "skip", None, "Europe/Stockholm", "11:00", b_overnight("SEK", "SWESTR", 3), lag_days=1),
    Dataset("riksbank", "govt_yields", "SE", "skip", None, "Europe/Stockholm", "17:30", b_sek_govt),
    Dataset("ecb", "policy_rates", "TARGET", "skip", None, "Europe/Berlin", "15:00", b_policy_eur),
    Dataset("ecb", "estr", "TARGET", "skip", None, "Europe/Berlin", "08:00", b_overnight("EUR", "ESTR", 3), lag_days=1),
    Dataset("ecb", "fx_reference", "TARGET", "skip", None, "Europe/Berlin", "16:00", b_ecb_fx),
    Dataset("ecb", "aaa_yield_curve", "TARGET", "skip", None, "Europe/Berlin", "12:00", b_eur_govt, lag_days=1),
    Dataset("nyfed", "fed_funds_target", "US", "skip", None, "America/New_York", "08:00", b_policy_usd),
    Dataset("nyfed", "sofr", "US", "skip", None, "America/New_York", "08:00", b_overnight("USD", "SOFR", 2), lag_days=1),
    Dataset("ustreasury", "par_yield_curve", "US", "skip", None, "America/New_York", "18:00", b_ust),
    Dataset("swedbankers", "stibor", "SE", "skip", None, "Europe/Stockholm", "11:05", b_ibor("SEK", "STIBOR", STIBOR)),
    Dataset("emmi", "euribor", "TARGET", "skip", None, "Europe/Brussels", "11:00", b_ibor("EUR", "EURIBOR", EURIBOR)),
    Dataset("rateslink", "ois_swaps", "VENDOR", "stale", "multi", "Europe/Stockholm", "15:00", b_ois_swaps),
    Dataset("rateslink", "ibor_swaps", "VENDOR", "stale", "multi", "Europe/Stockholm", "15:00", b_ibor_swaps),
    Dataset("stoxx", "index_close", "TARGET", "skip", None, "Europe/Zurich", "18:00", b_index("SX5E")),
    Dataset("stoxx", "index_dividends", "TARGET", "skip", None, "Europe/Zurich", "18:30", b_index_divs("SX5E")),
    Dataset("spdji", "index_close", "US", "skip", None, "America/New_York", "17:15", b_index("SPX")),
    Dataset("spdji", "index_dividends", "US", "skip", None, "America/New_York", "18:00", b_index_divs("SPX")),
    Dataset("nasdaqnordic", "index_close", "SE", "skip", None, "Europe/Stockholm", "17:45", b_index("OMXS30")),
    Dataset("nasdaqnordic", "index_dividends", "SE", "skip", None, "Europe/Stockholm", "18:00", b_index_divs("OMXS30")),
    Dataset("volfeed", "equity_vol_surface", "VENDOR", "stale", "index", "Europe/Stockholm", "15:00", b_vol_surface),
    Dataset("volfeed", "implied_dividends", "VENDOR", "stale", "index", "Europe/Stockholm", "15:00", b_implied_divs),
    Dataset("fxfeed", "spot_snapshot", "VENDOR", "skip", None, "Europe/Stockholm", "15:00", b_fx_spot),
    Dataset("bondfeed", "govt_bond_prices", "VENDOR", "stale", "ccy", "Europe/Stockholm", "15:00", b_bond_prices),
    Dataset("bondfeed", "bond_reference", "VENDOR", "skip", None, "Europe/London", "06:00", b_bond_reference),
]

# Exchange-traded derivatives (listed.py): settlement files in the long quote schema, keyed by the
# exchange's own symbol. Their series/reference files have each exchange's native layout and are
# listed separately in REFERENCE_DATASETS (written by ingest.write_reference, not the quote ingester).
def _settle(exchange):
    def f(w):
        from .listed import settlements
        return settlements(w, exchange)
    return f


EXCHANGE_DATASETS = [
    Dataset("eurex", "daily_settlement", "TARGET", "skip", None, "Europe/Berlin", "18:30", _settle("eurex")),
    Dataset("cboe", "spx_settlement", "US", "skip", None, "America/New_York", "17:30", _settle("cboe")),
    Dataset("cme", "eod_settlement", "US", "skip", None, "America/Chicago", "16:45", _settle("cme")),
    Dataset("nasdaqnordic", "derivatives_settlement", "SE", "skip", None, "Europe/Stockholm", "18:15", _settle("nasdaqnordic")),
]
DATASETS += EXCHANGE_DATASETS


@dataclass
class ReferenceDataset:
    """A static-data file in the source's own column layout (one file per publication day)."""
    source: str
    dataset: str
    exchange: str
    calendar: str
    tz: str
    publish_time: str


REFERENCE_DATASETS = [
    ReferenceDataset("eurex", "series_reference", "eurex", "TARGET", "Europe/Berlin", "20:00"),
    ReferenceDataset("cboe", "series_list", "cboe", "US", "America/New_York", "19:00"),
    ReferenceDataset("cme", "contract_specs", "cme", "US", "America/Chicago", "18:00"),
    ReferenceDataset("nasdaqnordic", "instrument_list", "nasdaqnordic", "SE", "Europe/Stockholm", "19:30"),
]


# for 'stale' datasets: which local calendar a ticker follows
def local_calendar_for(ds: Dataset, df: pd.DataFrame) -> pd.Series:
    if ds.local_calendar == "multi":
        return df.currency.map(CCY_CAL)
    if ds.local_calendar == "index":
        return df.ticker.map(INDEX_CAL)
    if ds.local_calendar == "ccy":
        return df.currency.map(CCY_CAL)
    raise ValueError(ds.local_calendar)
