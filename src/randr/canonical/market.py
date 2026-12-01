"""Raw -> canonical market data.

Per raw dataset: latest ingested print wins (late corrections applied), republications on a closed local market
are dropped, spike-and-revert fat fingers are dropped, units become decimal, vendor tickers become canonical ids.
Every change is written to the fix log. The output shape depends on what is observed:

* contracts that age (options, futures, bonds, indices, FX) -> <kind>_eod tables keyed by (date, instrument_id),
  the terms live in the universe;
* constant-maturity observables (curves, the vendor vol grid, implied dividends) -> keyed by curve/underlying + tenor.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from randr.marketdata import raw as rw
from randr.conventions.calendar import Calendars
from randr.marketdata.vendors import DATASETS, local_calendar_for

from . import io
from .contracts import Term

META = {(d.source, d.dataset): d for d in DATASETS}
_d = Term("date", "date", "", "Value date (the market date the observation describes)")
_iid = Term("instrument_id", "string", "", "Universe key")
_corr = Term("corrected", "bool", "", "True when a vendor correction replaced the first print")
_src = Term("source", "string", "", "source/dataset it came from")
_rev = Term("revised", "date", "", "Date the stored value was last published when a correction replaced the first print; empty if never corrected", required=False)

TABLES: dict[str, dict] = {
    "option_eod": dict(doc="Exchange settlement of every live listed option, per day until expiry (ages: same contract, shrinking T).",
                       terms=(_d, _iid, Term("settle_price", "float64", "index points", "Daily settlement price; intrinsic on expiry"),
                              Term("implied_vol", "float64", "decimal", "Exchange settlement IV; empty on expiry day and for prices below 2 ticks", required=False),
                              _corr, _src), key=("date", "instrument_id"), partition="date"),
    "future_eod": dict(doc="Exchange settlement of every live listed future.",
                       terms=(_d, _iid, Term("settle_price", "float64", "index points", "Daily settlement; final settlement on expiry"), _corr, _src),
                       key=("date", "instrument_id"), partition="date"),
    "bond_eod": dict(doc="Vendor bond prices per 100 nominal.",
                     terms=(_d, _iid, Term("clean_price", "float64", "per 100", "Clean price"), Term("accrued", "float64", "per 100", "Accrued interest"),
                            Term("dirty_price", "float64", "per 100", "clean + accrued"), _corr, _rev, _src), key=("date", "instrument_id"), partition=None),
    "index_eod": dict(doc="Official index closes and the index points of dividends going ex that day.",
                      terms=(_d, _iid, Term("close", "float64", "index points", "Official close"),
                             Term("dividend_points", "float64", "index points", "Index points of dividends ex on this date", required=False), _corr, _rev),
                      key=("date", "instrument_id"), partition=None),
    "fx_eod": dict(doc="FX quotes: market snapshot (bid/mid/ask) and the ECB reference rate (mid only).",
                   terms=(_d, _iid, _src, Term("bid", "float64", "quote ccy per base", "Bid", required=False),
                          Term("mid", "float64", "quote ccy per base", "Mid"), Term("ask", "float64", "quote ccy per base", "Ask", required=False), _corr, _rev),
                   key=("date", "instrument_id", "source"), partition=None),
    "rate_fixings": dict(doc="Policy rates, overnight benchmarks and IBOR fixings per rate index.",
                         terms=(_d, Term("published", "date", "", "Publication date (value date + publication lag)"),
                                Term("index_id", "string", "", "RATEIDX instrument_id"), Term("value", "float64", "decimal", "Rate, 0.0175 = 1.75 %"), _corr, _rev, _src),
                         key=("date", "index_id"), partition=None),
    "curve_quotes": dict(doc="Constant-maturity curve inputs: par swap rates, govt par yields and zero rates.",
                         terms=(_d, Term("curve_id", "string", "", "Curve identifier, <CCY>.<family>.<index>"),
                                Term("tenor", "string", "", "Normalised tenor (1W, 3M, 10Y)"), Term("tenor_years", "float64", "years", "Tenor as a year fraction"),
                                Term("quote_type", "string", "", "par_swap | par_yield | zero_rate"), Term("value", "float64", "decimal", "Rate"), _corr, _rev, _src),
                         key=("date", "curve_id", "tenor"), partition=None),
    "vol_surface": dict(doc="Vendor implied vols on a constant-maturity grid (does not age: '1M 100 %' is a new option every day).",
                        terms=(_d, Term("underlying_id", "string", "", "INDEX instrument_id"), Term("tenor", "string", "", "Constant-maturity tenor"),
                               Term("tenor_years", "float64", "years", "Tenor as a year fraction"),
                               Term("moneyness", "float64", "decimal", "Strike / spot, 1.0 = ATM spot"), Term("implied_vol", "float64", "decimal", "Implied vol"), _corr, _rev),
                        key=("date", "underlying_id", "tenor", "moneyness"), partition="date"),
    "implied_dividends": dict(doc="Vendor implied dividend points per index and calendar year.",
                              terms=(_d, Term("underlying_id", "string", "", "INDEX instrument_id"), Term("year", "int64", "", "Dividend year"),
                                     Term("dividend_points", "float64", "index points", "Implied dividends for the year"), _corr, _rev),
                              key=("date", "underlying_id", "year"), partition=None),
}
FIXES = (Term("dataset", "string", "", "source/dataset"), Term("date", "date", "", "Value date"), Term("ticker", "string", "", "Raw ticker", required=False),
         Term("field", "string", "", "Raw field", required=False), Term("action", "string", "", "applied_correction | dropped_outlier | dropped_holiday_republication | dropped_invalid"),
         Term("raw_value", "float64", "raw unit", "Value removed or first print", required=False),
         Term("value", "float64", "raw unit", "Value kept (corrections) or the neighbour (outliers)", required=False),
         Term("detail", "string", "", "Explanation", required=False))

DECIMAL_UNITS = {"pct": 0.01, "vol_pct": 0.01}
CURVES = {  # (source, dataset): [(ticker regex, curve_id, quote_type)]
    ("rateslink", "ois_swaps"): [(r"^SEK_SWESTR_OIS_", "SEK.OIS.SWESTR", "par_swap"), (r"^EUR_ESTR_OIS_", "EUR.OIS.ESTR", "par_swap"),
                                 (r"^USD_SOFR_OIS_", "USD.OIS.SOFR", "par_swap")],
    ("rateslink", "ibor_swaps"): [(r"^SEK_IRS_3M_", "SEK.IRS.STIBOR3M", "par_swap"), (r"^EUR_IRS_6M_", "EUR.IRS.EURIBOR6M", "par_swap")],
    ("riksbank", "govt_yields"): [(r"^SE_(?:TBILL|GVB)_", "SEK.GOVT.SGB", "par_yield")],
    ("ecb", "aaa_yield_curve"): [(r"^YC_AAA_SR_", "EUR.GOVT.AAA", "zero_rate")],
    ("ustreasury", "par_yield_curve"): [(r".", "USD.GOVT.UST", "par_yield")],
}
EXCHANGE = [("eurex", "daily_settlement"), ("cboe", "spx_settlement"), ("cme", "eod_settlement"), ("nasdaqnordic", "derivatives_settlement")]


def norm_tenor(t: str) -> str:
    t = t.strip().replace(" Mo", "M").replace(" Yr", "Y")
    return {"12M": "1Y"}.get(t, t)


def tenor_years(t: str) -> float:
    if t in ("ON", "TN"):
        return {"ON": 1, "TN": 2}[t] / 360
    n, u = float(t[:-1]), t[-1]
    return {"D": n / 365, "W": 7 * n / 365, "M": n / 12, "Y": n}[u]


class Cleaner:
    def __init__(self, root: Path, first_print: bool = False):
        self.root = root
        self.first_print = first_print        # keep the first print of every key: the data as it was before any correction
        self.fixes: list[pd.DataFrame] = []
        self.cal = Calendars("2018", "2032")

    def log(self, tag, df, action, raw_value=None, value=None, detail=None):
        if len(df) == 0:
            return
        self.fixes.append(pd.DataFrame(dict(dataset=tag, date=df.value_date.values, ticker=df.ticker.values, field=df.field.values,
                                            action=action, raw_value=raw_value, value=value, detail=detail)))

    def clean(self, src: str, ds: str, outlier_fields=None, skip_dates=None) -> pd.DataFrame:
        """Latest print per key, holiday republications and outliers removed, decimal units. Long format."""
        tag = f"{src}/{ds}"
        raw = rw.load(self.root, src, ds)
        corr = rw.corrections(raw)
        cur = rw.latest(raw, first=self.first_print)
        cur["corrected"] = False
        if len(corr):
            k = corr.set_index(rw.KEY).index
            cur.loc[cur.set_index(rw.KEY).index.isin(k), "corrected"] = True
            if not self.first_print:
                self.log(tag, corr, "applied_correction", corr.first_print.values, corr.corrected.values, "late vendor correction")
        cur["revised"] = pd.to_datetime(cur.ingested_at, utc=True).dt.tz_convert(None).dt.normalize().where(cur.corrected)
        m = META[(src, ds)]
        if m.holiday_mode == "stale":
            lc = local_calendar_for(m, cur).values
            closed = np.array([not self.cal.is_open(c, d.date()) for c, d in zip(lc, cur.value_date)])
            self.log(tag, cur[closed], "dropped_holiday_republication", cur.value[closed].values, None, "local market closed")
            cur = cur[~closed]
        bad = cur.value.isna() | ~np.isfinite(cur.value)
        sel = cur if outlier_fields is None else cur[cur.field.isin(outlier_fields)]
        if skip_dates is not None:   # genuine one-day spikes (e.g. SOFR at month end) are not fat fingers
            sel = sel[~sel.value_date.isin(skip_dates)]
        out = rw.outliers(sel) if len(sel) else sel.iloc[:0]
        if len(out):
            self.log(tag, out, "dropped_outlier", out.value.values, out.prev.values, "spike and revert")
            bad |= cur.index.isin(out.index)
        if "implied_vol" in set(cur.field):
            neg = (cur.field == "implied_vol") & (cur.value <= 0)
            self.log(tag, cur[neg & ~bad], "dropped_invalid", cur.value[neg & ~bad].values, None, "non-positive implied vol")
            bad |= neg
        cur = cur[~bad].copy()
        cur["value"] = cur.value * cur.unit.map(DECIMAL_UNITS).fillna(1.0)
        cur["source"] = tag
        return cur


def chain_outliers(w: pd.DataFrame, opt_terms: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Cross-sectional checks on each option chain (date, root, expiry, call/put), sorted by strike.

    Price: settlements must be convex in strike (butterfly test on three adjacent strikes, 4 ticks + 3% tolerance);
    the chain ends, which have no butterfly, are checked for gross breaks of strike monotonicity. Time-series tests do not work here: a cheap short-dated
    option can triple in a day for real. IV: each point must be within a factor 1.5 of its neighbours' mean.
    Returns (bad_price, bad_iv) boolean Series aligned to w.
    """
    t = opt_terms.drop_duplicates("instrument_id", keep="last").set_index("instrument_id")[["root", "expiry", "cp", "strike", "tick_size"]]
    x = w.join(t, on="instrument_id").sort_values(["date", "root", "expiry", "cp", "strike"])
    g = x.groupby(["date", "root", "expiry", "cp"], sort=False)
    p = x.settle_price
    k = x.strike
    p1, p3 = g.settle_price.shift(1), g.settle_price.shift(-1)
    k1, k3 = g.strike.shift(1), g.strike.shift(-1)
    # Butterfly on three adjacent strikes (unequal spacing allowed), in price units: the price interpolated from the
    # two neighbours minus the price itself. Settlement prices are convex in strike, so it is >= 0 up to tick rounding.
    # A print that is too high makes its own butterfly negative; one that is too low makes both neighbours' negative.
    w = (k3 - k) / (k3 - k1)
    fly = w * p1 + (1 - w) * p3 - p
    tol = 4 * x.tick_size + 0.03 * p   # settlements carry per-strike vol noise; long-dated wide-strike flies are small
    # The signature decides which print is wrong: a high print has fly ~ -e with neighbours ~ +e/2, a low print the
    # mirror image. Requiring the signature keeps the good neighbours of a bad print.
    gf = fly.groupby([x.date, x.root, x.expiry, x.cp], sort=False)
    f1, f3 = gf.shift(1), gf.shift(-1)
    high = (fly < -tol) & (f1.isna() | (f1 > 0)) & (f3.isna() | (f3 > 0)) & (-fly > np.fmax(f1, f3).fillna(0))
    low = (fly > tol) & (f1 < -tol / 2) & (f3 < -tol / 2) & (fly > np.fmax(-f1, -f3))
    bad_p = high | low
    # chain ends have no butterfly: flag gross breaks of strike monotonicity only
    call = x.cp == "C"
    end = p1.isna() | p3.isna()
    nb = np.where(p1.notna(), p1, p3)
    wrong_way = np.where(call == p1.notna(), p > nb, p < nb)   # calls fall with strike, puts rise
    gross = np.abs(p - nb) > 0.5 * np.maximum(np.abs(nb), 10 * x.tick_size)
    bad_p = bad_p | (end & wrong_way & gross)
    iv = x.implied_vol
    gi = x[iv.notna()].groupby(["date", "root", "expiry", "cp"], sort=False).implied_vol
    nb = pd.concat([gi.shift(1), gi.shift(-1)], axis=1).mean(axis=1).reindex(x.index)
    bad_iv = iv.notna() & nb.notna() & (np.abs(np.log(iv.clip(lower=1e-6) / nb)) > np.log(1.5))
    return pd.Series(bad_p, index=x.index).reindex(w.index), bad_iv.reindex(w.index)


def _wide(cur: pd.DataFrame, index: list[str], fields: dict[str, str]) -> pd.DataFrame:
    w = cur[cur.field.isin(fields)].pivot_table(index=index, columns="field", values="value", aggfunc="first").reset_index()
    c = cur[cur.field.isin(fields)].groupby(index).agg(corrected=("corrected", "any"), revised=("revised", "max")).reset_index()
    return w.merge(c, on=index).rename(columns=fields)


def _map(cur: pd.DataFrame, xref: pd.DataFrame, symbol: pd.Series | None = None) -> pd.Series:
    """Raw ticker -> instrument_id through the xref, honouring validity windows."""
    sym = cur.ticker if symbol is None else symbol
    x = xref[xref.source.isin(cur.source.unique())][["source", "symbol", "instrument_id", "valid_from", "valid_to"]]
    d = cur.as_of_date if "as_of_date" in cur else cur.value_date   # xref validity is in as_of (publication) dates
    m = pd.DataFrame(dict(source=cur.source.values, symbol=sym.values, d=d.values, i=np.arange(len(cur)))).merge(
        x, on=["source", "symbol"], how="left")
    m = m[m.instrument_id.isna() | ((m.d >= m.valid_from) & (m.d <= m.valid_to + pd.Timedelta(days=7)))].drop_duplicates("i")
    out = pd.Series(None, index=range(len(cur)), dtype=object)
    out[m.i.values] = m.instrument_id.values
    return pd.Series(out.values, index=cur.index)


def build(root: Path, u: dict[str, pd.DataFrame], cleaner: Cleaner | None = None, listed: bool = True) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Raw -> canonical tables and the fix log. listed=False skips the exchange files (the first-print build needs only SNAP)."""
    c = cleaner or Cleaner(root)
    xref = u["xref"]
    t: dict[str, list[pd.DataFrame]] = {k: [] for k in TABLES}

    # rate fixings
    for src, ds in [("riksbank", "policy_rate"), ("ecb", "policy_rates"), ("nyfed", "fed_funds_target"), ("riksbank", "swestr"),
                    ("ecb", "estr"), ("nyfed", "sofr"), ("swedbankers", "stibor"), ("emmi", "euribor")]:
        month_end = None
        if ds == "sofr":
            d = pd.bdate_range("2018-01-01", "2032-12-31")
            month_end = d[d.to_series().groupby(d.to_period("M")).transform("max") == d]
        cur = c.clean(src, ds, skip_dates=month_end)
        sym = cur.ticker + "." + cur.field if ds == "fed_funds_target" else cur.ticker
        t["rate_fixings"].append(cur.assign(date=cur.value_date, published=cur.as_of_date, index_id=_map(cur, xref, sym)))
    # curves
    for (src, ds), rules in CURVES.items():
        cur = c.clean(src, ds)
        cid, qt = pd.Series(None, index=cur.index, dtype=object), pd.Series(None, index=cur.index, dtype=object)
        for pat, curve, q in rules:
            hit = cur.ticker.str.contains(pat, regex=True) & cid.isna()
            cid[hit], qt[hit] = curve, q
        ten = cur.tenor.map(norm_tenor)
        t["curve_quotes"].append(cur.assign(date=cur.value_date, curve_id=cid, tenor=ten, tenor_years=ten.map(tenor_years), quote_type=qt))
    # indices
    for src in ("stoxx", "spdji", "nasdaqnordic"):
        cl = c.clean(src, "index_close")
        dv = c.clean(src, "index_dividends", outlier_fields=[])
        w = _wide(pd.concat([cl, dv]), ["value_date", "ticker"],
                  {"close": "close", "dividend_points": "dividend_points"})
        w = w.dropna(subset=["close"])   # dividend file arrived on a day the close file did not
        w["source"] = f"{src}/index_close"
        t["index_eod"].append(w.assign(date=w.value_date, instrument_id=_map(w, xref)))
    # vendor vol grid + implied dividends
    v = c.clean("volfeed", "equity_vol_surface")
    ten = v.tenor.map(norm_tenor)
    t["vol_surface"].append(v.assign(date=v.value_date, underlying_id=_map(v, xref), tenor=ten, tenor_years=ten.map(tenor_years),
                                     moneyness=v.strike / 100, implied_vol=v.value))
    dv = c.clean("volfeed", "implied_dividends")
    t["implied_dividends"].append(dv.assign(date=dv.value_date, underlying_id=_map(dv, xref), year=dv.tenor.astype(int), dividend_points=dv.value))
    # FX
    fx = c.clean("fxfeed", "spot_snapshot")
    w = _wide(fx, ["value_date", "ticker"], {"bid": "bid", "mid": "mid", "ask": "ask"}).assign(source="fxfeed/spot_snapshot")
    w["mid"] = w.mid.fillna((w.bid + w.ask) / 2)
    w = w.dropna(subset=["mid"])
    t["fx_eod"].append(w.assign(date=w.value_date, instrument_id=_map(w, xref)))
    ecb = c.clean("ecb", "fx_reference")
    t["fx_eod"].append(ecb.assign(date=ecb.value_date, instrument_id=_map(ecb, xref), mid=ecb.value))
    # bonds
    b = c.clean("bondfeed", "govt_bond_prices")
    w = _wide(b, ["value_date", "ticker"], {"clean_price": "clean_price", "accrued": "accrued"}).assign(source="bondfeed/govt_bond_prices")
    w = w.dropna(subset=["clean_price", "accrued"])
    t["bond_eod"].append(w.assign(date=w.value_date, instrument_id=_map(w, xref), dirty_price=w.clean_price + w.accrued))
    # listed derivatives
    for src, ds in EXCHANGE:
        if not listed or not (root / src / ds).exists():
            continue
        cur = c.clean(src, ds, outlier_fields=[])   # chains are checked cross-sectionally below; futures by time series
        cur = cur.assign(instrument_id=_map(cur, xref))
        fut = cur[cur.instrument_id.str.startswith("FUT.")]
        fo = rw.outliers(fut) if len(fut) else fut.iloc[:0].assign(prev=np.nan)
        c.log(f"{src}/{ds}", fo, "dropped_outlier", fo.value.values, fo.prev.values, "spike and revert")
        cur = cur.drop(fo.index)
        px = cur[cur.field == "settlement_price"][["value_date", "instrument_id", "value", "corrected", "source"]].rename(columns={"value": "settle_price"})
        iv = cur[cur.field == "implied_vol"][["value_date", "instrument_id", "value", "corrected"]].rename(columns={"value": "implied_vol", "corrected": "c2"})
        w = px.merge(iv, on=["value_date", "instrument_id"], how="left")
        w["corrected"] = w.corrected | w.c2.fillna(False).astype(bool)
        w["date"] = w.value_date
        o = w[w.instrument_id.str.startswith("OPT.")].copy()
        if len(o):
            bad_p, bad_iv = chain_outliers(o, u["terms/OPT"])
            lg = o.assign(ticker=o.instrument_id, field="settlement_price")
            c.log(f"{src}/{ds}", lg[bad_p], "dropped_outlier", o.settle_price[bad_p].values, None, "breaks strike monotonicity in its chain")
            lg = lg.assign(field="implied_vol")
            c.log(f"{src}/{ds}", lg[bad_iv & ~bad_p], "dropped_outlier", o.implied_vol[bad_iv & ~bad_p].values, None, "off its smile")
            o.loc[bad_iv, "implied_vol"] = np.nan
            o = o[~bad_p]
        t["option_eod"].append(o)
        t["future_eod"].append(w[w.instrument_id.str.startswith("FUT.")])

    out = {}
    for name, parts in t.items():
        if not any(len(p) for p in parts):
            continue
        df = pd.concat([p for p in parts if len(p)], ignore_index=True)
        idcol = {"rate_fixings": "index_id", "curve_quotes": "curve_id"}.get(name, "underlying_id" if name in ("vol_surface", "implied_dividends") else "instrument_id")
        unmapped = df[idcol].isna()
        if unmapped.any():
            raise ValueError(f"{name}: {int(unmapped.sum())} rows without a canonical id, e.g. {df[unmapped].head(3).to_dict('records')}")
        key = list(TABLES[name]["key"])
        out[name] = df.sort_values(key).drop_duplicates(key, keep="last").reset_index(drop=True)
    fixes = pd.concat(c.fixes, ignore_index=True) if c.fixes else pd.DataFrame(columns=[f.name for f in FIXES])
    return out, fixes


# ------------------------------------------------------------------ point in time (decision A3)
SNAP = ("curve_quotes", "bond_eod", "index_eod", "fx_eod", "rate_fixings", "implied_dividends", "vol_surface")   # what a Snapshot reads
CORRECTIONS = (Term("table", "string", "", "Canonical table"), Term("key", "string", "", "Key columns joined by |, dates as YYYY-MM-DD"),
               Term("column", "string", "", "Value column that was corrected"), Term("first_print", "float64", "", "Value before the correction; empty if the key had no first print", required=False),
               Term("final", "float64", "", "Value after the correction"), Term("revised", "date", "", "Date the correction was published"))


def key_str(df: pd.DataFrame, key) -> pd.Series:
    parts = [pd.to_datetime(df[k]).dt.strftime("%Y-%m-%d") if k in ("date", "published") else df[k].astype(str) for k in key]
    return parts[0].str.cat(parts[1:], sep="|") if len(parts) > 1 else parts[0]


def corrections(final: dict[str, pd.DataFrame], first: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """What each correction changed: the corrected rows of the final tables against the same keys in a first-print build."""
    out = []
    for name in SNAP:
        key = list(TABLES[name]["key"])
        F = final[name]
        F = F[F.corrected]
        if F.empty:
            continue
        cols = [t.name for t in TABLES[name]["terms"] if t.dtype == "float64" and t.name not in key]
        m = F.merge(first[name][key + cols], on=key, how="left", suffixes=("", "__first"))
        ks = key_str(m, key)
        for c in cols:
            a, b = m[c], m[c + "__first"]
            d = ~((a == b) | (a.isna() & b.isna()))
            out.append(pd.DataFrame(dict(table=name, key=ks[d].values, column=c, first_print=b[d].values, final=a[d].values, revised=m.revised[d].values)))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=[t.name for t in CORRECTIONS])


def write(tables: dict[str, pd.DataFrame], fixes: pd.DataFrame, out: Path, corr: pd.DataFrame | None = None) -> None:
    if corr is not None:
        io.write_table(corr, CORRECTIONS, out / "quality" / "corrections.parquet")
    for name, df in tables.items():
        spec = TABLES[name]
        p = out / "market" / (name if spec["partition"] else f"{name}.parquet")
        io.write_table(df, spec["terms"], p, partition_by_year=spec["partition"])
    io.write_table(fixes, FIXES, out / "quality" / "fixes.parquet")


def load(out: Path | str, table: str, start=None, end=None, columns=None, as_of=None) -> pd.DataFrame:
    """Read a canonical market table, optionally between two dates (partition pruning on year).

    as_of (A3, SNAP tables, all columns): the table as it stood at the end of that day: nothing dated or published after it, and a
    value corrected after it has its first print back (a key with no first print is dropped). Without as_of, the final data."""
    import pyarrow.dataset as pads
    spec = TABLES[table]
    p = Path(out) / "market" / (table if spec["partition"] else f"{table}.parquet")
    f = None
    if start is not None:
        f = pads.field("date") >= pd.Timestamp(start).date()
    if end is not None:
        g = pads.field("date") <= pd.Timestamp(end).date()
        f = g if f is None else f & g
    df = io.read_table(p, columns=columns, filters=f)
    if "date" in df:
        df["date"] = pd.to_datetime(df.date)
    return df if as_of is None else _as_of(Path(out), table, df, pd.Timestamp(as_of).normalize())


def _as_of(out: Path, table: str, df: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    if table not in SNAP:
        raise ValueError(f"{table} has no point-in-time view; as_of works on {SNAP}")
    df = df[df.date <= as_of]
    if table == "rate_fixings":
        df = df[pd.to_datetime(df.published) <= as_of]
    cor = io.read_table(out / "quality" / "corrections.parquet")
    cor = cor[(cor.table == table) & (pd.to_datetime(cor.revised) > as_of)]
    if cor.empty:
        return df
    df = df.copy()
    ks = key_str(df, TABLES[table]["key"])
    for c, g in cor.groupby("column"):
        first = g.set_index("key").first_print
        hit = ks.isin(first.index).values
        if hit.any():
            df.loc[hit, c] = ks[hit].map(first).astype(float).values
    nofirst = cor[cor.first_print.isna()].key
    return df[~ks.isin(nofirst).values]
