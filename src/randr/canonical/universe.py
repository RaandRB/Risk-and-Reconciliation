"""Build the contract universe (security master) from raw sources.

    data/canonical/universe/instruments.parquet   one row per instrument (common header, contracts.HEADER)
    data/canonical/universe/terms/<TYPE>.parquet   type-specific terms, SCD2-versioned (contracts.VERSIONING + type terms)
    data/canonical/universe/xref.parquet           source symbol -> instrument_id, with validity (contracts.XREF)

Every exchange publishes its series list in its own layout; one adapter per source maps it to canonical terms.
Reference entities (indices, FX pairs, rate indices) are defined here and validated against the raw data.
OTC trades are added by the book (source='book') through register_book().
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as pads

from randr.marketdata import raw as rw

from . import io
from .contracts import HEADER, TYPES, VERSIONING, XREF

# product master: exchange product code -> underlying index (static configuration, like a real product file)
PRODUCT_UNDERLYING = {"OESX": "SX5E", "FESX": "SX5E", "SPX": "SPX", "ES": "SPX", "OMXS30": "OMXS30"}
INDEX_DEF = {  # code: ccy, calendar, publisher, raw source
    "SX5E": ("EUR", "TARGET", "STOXX", "stoxx"), "SPX": ("USD", "US", "S&P DJI", "spdji"),
    "OMXS30": ("SEK", "SE", "Nasdaq Nordic", "nasdaqnordic"),
}
INDEX_NAME = {"SX5E": "EURO STOXX 50", "SPX": "S&P 500", "OMXS30": "OMX Stockholm 30"}
FX_DEF = {"EURSEK": 4, "EURUSD": 5, "USDSEK": 4}
# id: (ccy, kind, tenor, tenor_years, administrator, day_count, lag, [(source/dataset, symbol)])
RATE_DEF = {
    "RATE.RIKSBANK_POLICY": ("SEK", "policy", "ON", 1 / 360, "Riksbank", "ACT/360", 0, [("riksbank/policy_rate", "RIKSBANK_POLICY")]),
    "RATE.ECB_DFR": ("EUR", "policy", "ON", 1 / 360, "ECB", "ACT/360", 0, [("ecb/policy_rates", "ECB_DFR")]),
    "RATE.ECB_MRO": ("EUR", "policy", "ON", 1 / 360, "ECB", "ACT/360", 0, [("ecb/policy_rates", "ECB_MRO")]),
    "RATE.ECB_MLF": ("EUR", "policy", "ON", 1 / 360, "ECB", "ACT/360", 0, [("ecb/policy_rates", "ECB_MLF")]),
    "RATE.FFTR_LOWER": ("USD", "policy", "ON", 1 / 360, "Federal Reserve", "ACT/360", 0, [("nyfed/fed_funds_target", "FFTR.lower")]),
    "RATE.FFTR_UPPER": ("USD", "policy", "ON", 1 / 360, "Federal Reserve", "ACT/360", 0, [("nyfed/fed_funds_target", "FFTR.upper")]),
    "RATE.SWESTR": ("SEK", "overnight", "ON", 1 / 360, "Riksbank", "ACT/360", 1, [("riksbank/swestr", "SWESTR")]),
    "RATE.ESTR": ("EUR", "overnight", "ON", 1 / 360, "ECB", "ACT/360", 1, [("ecb/estr", "ESTR")]),
    "RATE.SOFR": ("USD", "overnight", "ON", 1 / 360, "NY Fed", "ACT/360", 1, [("nyfed/sofr", "SOFR")]),
}
for _t, _y in {"TN": 2 / 360, "1W": 7 / 360, "1M": 1 / 12, "3M": 0.25, "6M": 0.5}.items():
    RATE_DEF[f"RATE.STIBOR.{_t}"] = ("SEK", "term", _t, _y, "Swedish Bankers' Association", "ACT/360", 0, [("swedbankers/stibor", f"STIBOR{_t}")])
for _t, _y in {"1W": 7 / 360, "1M": 1 / 12, "3M": 0.25, "6M": 0.5, "12M": 1.0}.items():
    RATE_DEF[f"RATE.EURIBOR.{_t}"] = ("EUR", "term", _t, _y, "EMMI", "ACT/360", 0, [("emmi/euribor", f"EURIBOR{_t}")])


def load_reference(root: Path, source: str, dataset: str) -> pd.DataFrame:
    df = pads.dataset(root / source / dataset, format="parquet", partitioning=None).to_table().to_pandas()
    df["as_of_date"] = pd.to_datetime(df.as_of_date)
    return df


def _date(s) -> pd.Series:
    return pd.to_datetime(s).dt.normalize()


# ---------------------------------------------------------------------------- exchange adapters
def _common(df, src, symbol, symbol_type, venue, root, expiry, ccy, multiplier, tick, cp=None, strike=None):
    out = pd.DataFrame(dict(as_of_date=df.as_of_date.values, source=src, symbol=np.asarray(symbol), symbol_type=symbol_type,
                            venue=venue, root=np.asarray(root), expiry=_date(pd.Series(np.asarray(expiry))).values,
                            ccy=np.asarray(ccy), multiplier=np.asarray(multiplier, float), tick_size=np.asarray(tick, float)))
    out["underlying_id"] = "INDEX." + out.root.map(PRODUCT_UNDERLYING)
    if cp is None:
        out["type"] = "FUT"
        out["instrument_id"] = "FUT." + out.root + "." + pd.to_datetime(out.expiry).dt.strftime("%Y%m")
    else:
        out["cp"] = np.asarray(cp)
        out["strike"] = np.asarray(strike, float)
        out["type"] = np.where(out.cp.isna(), "FUT", "OPT")
        k = pd.Series(out.strike).map(lambda x: "" if pd.isna(x) else f"{x:g}")
        fut_id = "FUT." + out.root + "." + pd.to_datetime(out.expiry).dt.strftime("%Y%m")
        opt_id = "OPT." + out.root + "." + pd.to_datetime(out.expiry).dt.strftime("%Y%m%d") + "." + out.cp.fillna("") + "." + k
        out["instrument_id"] = np.where(out.type == "OPT", opt_id, fut_id)
    out["exercise"] = np.where(out.type == "OPT", "european", None)
    out["settlement"] = "cash"
    out["exchange"] = venue
    return out


def adapt_eurex(df):
    return _common(df, "eurex/series_reference", df.symbol, "exchange_symbol", "Eurex", df.product_id, df.last_trading_day,
                   df.currency, df.contract_size, df.tick_size, cp=df.call_put_flag, strike=df.exercise_price)


def adapt_cboe(df):
    return _common(df, "cboe/series_list", df.osi_symbol, "osi", "Cboe", df.root.str.strip(), df.expiration, "USD",
                   df.multiplier, df.min_tick, cp=df.put_call, strike=df.strike)


def adapt_cme(df):
    return _common(df, "cme/contract_specs", df.symbol, "exchange_symbol", "CME", df.product_code, df.last_trade_date, "USD",
                   df.contract_unit, df.tick_size)


def adapt_nasdaq(df):
    cp = df.option_type.map({"Call": "C", "Put": "P"})
    out = _common(df, "nasdaqnordic/instrument_list", df.symbol, "exchange_symbol", "Nasdaq Stockholm", df.underlying,
                  df.expiration_date, df.currency, df.contract_size, np.where(df.instrument_type == "Option", 0.01, 0.25),
                  cp=cp, strike=df.strike_price)
    isin = out.copy()
    isin["symbol"] = df["isin"].values
    isin["symbol_type"] = "isin"
    return pd.concat([out, isin], ignore_index=True)


ADAPTERS = {("eurex", "series_reference"): adapt_eurex, ("cboe", "series_list"): adapt_cboe,
            ("cme", "contract_specs"): adapt_cme, ("nasdaqnordic", "instrument_list"): adapt_nasdaq}


# ---------------------------------------------------------------------------- versioning
def scd2(obs: pd.DataFrame, terms: list[str]) -> pd.DataFrame:
    """obs: one row per (instrument_id, as_of_date) with the terms seen that day -> one row per version."""
    obs = obs.drop_duplicates(["instrument_id", "as_of_date"]).sort_values(["instrument_id", "as_of_date"])
    h = pd.util.hash_pandas_object(obs[terms].astype(str), index=False).values
    new = np.r_[True, (h[1:] != h[:-1]) | (obs.instrument_id.values[1:] != obs.instrument_id.values[:-1])]
    obs = obs.assign(_v=np.cumsum(new))
    agg = obs.groupby("_v").agg(valid_from=("as_of_date", "min"), valid_to=("as_of_date", "max"),
                                **{t: (t, "first") for t in ["instrument_id"] + terms}).reset_index(drop=True)
    agg["version"] = agg.groupby("instrument_id").cumcount() + 1
    last = agg.groupby("instrument_id").version.transform("max") == agg.version
    agg.loc[last, "valid_to"] = pd.NaT   # current version is open-ended
    return agg


# ---------------------------------------------------------------------------- build
def _seen(root: Path, src: str, ds: str, symbols: dict[str, str] | None = None, field_symbols=False) -> pd.DataFrame:
    """First/last as_of_date per raw ticker (or ticker.field) of a long-schema dataset."""
    t = pads.dataset(root / src / ds, format="parquet", partitioning=None).to_table(columns=["as_of_date", "ticker", "field"]).to_pandas()
    t["as_of_date"] = pd.to_datetime(t.as_of_date)
    sym = t.ticker + "." + t.field if field_symbols else t.ticker
    g = t.assign(symbol=sym).groupby("symbol").as_of_date.agg(["min", "max"]).reset_index()
    g["source"] = f"{src}/{ds}"
    return g


def build(root: Path, cleaner=None) -> dict[str, pd.DataFrame]:
    """cleaner: market.Cleaner shared with the market build so reference-data fixes land in the same fix log."""
    from .market import Cleaner
    cleaner = cleaner or Cleaner(root)
    headers, terms, xrefs = [], {}, []

    def xref_from(seen: pd.DataFrame, mapping: dict[str, str], symbol_type="vendor_ticker"):
        s = seen[seen.symbol.isin(mapping)]
        xrefs.append(pd.DataFrame(dict(source=s.source, symbol=s.symbol, symbol_type=symbol_type,
                                       instrument_id=s.symbol.map(mapping), valid_from=s["min"], valid_to=s["max"])))

    # -------- indices
    rows = []
    for code, (ccy, cal, pub, src) in INDEX_DEF.items():
        iid = f"INDEX.{code}"
        rows.append(dict(instrument_id=iid, ccy=ccy, calendar=cal, publisher=pub, return_type="price"))
        for ds in ("index_close", "index_dividends"):
            xref_from(_seen(root, src, ds), {code: iid})
    for ds in ("equity_vol_surface", "implied_dividends"):
        xref_from(_seen(root, "volfeed", ds), {c: f"INDEX.{c}" for c in INDEX_DEF})
    idx = pd.DataFrame(rows)
    headers.append(idx.assign(type="INDEX", name=idx.instrument_id.str[6:].map(INDEX_NAME), underlying_id=None,
                              venue=idx.instrument_id.str[6:].map({k: v[2] for k, v in INDEX_DEF.items()}), expiry=pd.NaT,
                              source=idx.instrument_id.str[6:].map({k: v[3] + "/index_close" for k, v in INDEX_DEF.items()})))
    terms["INDEX"] = idx

    # -------- FX pairs
    fx = pd.DataFrame([dict(instrument_id=f"FX.{p}", base_ccy=p[:3], quote_ccy=p[3:], quote_digits=d) for p, d in FX_DEF.items()])
    xref_from(_seen(root, "fxfeed", "spot_snapshot"), {p: f"FX.{p}" for p in FX_DEF})
    xref_from(_seen(root, "ecb", "fx_reference"), {"SEK": "FX.EURSEK", "USD": "FX.EURUSD"})
    headers.append(fx.assign(type="FXPAIR", name=fx.base_ccy + "/" + fx.quote_ccy, ccy=fx.quote_ccy, underlying_id=None,
                             venue="OTC", expiry=pd.NaT, source="fxfeed/spot_snapshot"))
    terms["FXPAIR"] = fx

    # -------- rate indices
    rt = pd.DataFrame([dict(instrument_id=k, ccy=v[0], kind=v[1], tenor=v[2], tenor_years=v[3], administrator=v[4],
                            day_count=v[5], publication_lag_days=v[6]) for k, v in RATE_DEF.items()])
    by_src: dict[str, dict[str, str]] = {}
    for k, v in RATE_DEF.items():
        for src, sym in v[7]:
            by_src.setdefault(src, {})[sym] = k
    for src, mapping in by_src.items():
        s, d = src.split("/")
        xref_from(_seen(root, s, d, field_symbols=src == "nyfed/fed_funds_target"), mapping)
    headers.append(rt.assign(type="RATEIDX", name=rt.instrument_id.str[5:].str.replace(".", " ") + " (" + rt.kind + ")",
                             underlying_id=None, venue=rt.administrator, expiry=pd.NaT,
                             source=rt.instrument_id.map({k: v[7][0][0] for k, v in RATE_DEF.items()})))
    terms["RATEIDX"] = rt

    # -------- bonds (long-schema vendor reference file)
    b = cleaner.clean("bondfeed", "bond_reference")   # vendor static data gets fat-fingered too
    b["value"] = b.value * np.where(b.field == "coupon", 100, 1)   # clean() made pct decimal; keep vendor pct here
    bw = b.pivot_table(index=["value_date", "ticker", "currency"], columns="field", values="value").reset_index()
    bw = bw.sort_values(["ticker", "value_date"])
    flds = ["coupon", "coupon_freq", "issue_yyyymmdd", "maturity_yyyymmdd"]
    bw[flds] = bw.groupby("ticker")[flds].transform(lambda s: s.ffill().bfill())   # a dropped print leaves a hole: carry the static value
    issuer = bw.ticker.str.split().str[0]
    mat = pd.to_datetime(bw.maturity_yyyymmdd.astype(int).astype(str))
    bw = bw.assign(as_of_date=bw.value_date, instrument_id="BOND." + issuer + "." + mat.dt.strftime("%Y%m%d"), issuer=issuer,
                   ccy=bw.currency, coupon=(bw.coupon / 100).round(8), coupon_freq=bw.coupon_freq.astype(int),
                   issue_date=pd.to_datetime(bw.issue_yyyymmdd.astype(int).astype(str)), maturity_date=mat,
                   day_count="ACT/ACT ICMA", redemption=100.0)
    bt = [t.name for t in TYPES["BOND"].terms]
    terms["BOND"] = scd2(bw, bt)
    cur = terms["BOND"].drop_duplicates("instrument_id", keep="last")
    headers.append(cur.assign(type="BOND", name=bw.groupby("instrument_id").ticker.first().reindex(cur.instrument_id).values,
                              underlying_id=None, venue="OTC", expiry=cur.maturity_date, source="bondfeed/bond_reference"))
    sb = bw.groupby(["ticker", "instrument_id"]).as_of_date.agg(["min", "max"]).reset_index()
    for ds in ("bond_reference", "govt_bond_prices"):
        xrefs.append(pd.DataFrame(dict(source=f"bondfeed/{ds}", symbol=sb.ticker, symbol_type="vendor_ticker",
                                       instrument_id=sb.instrument_id, valid_from=sb["min"], valid_to=sb["max"])))

    # -------- listed derivatives (exchange-native reference files)
    obs = []
    for (src, ds), adapt in ADAPTERS.items():
        if (root / src / ds).exists():
            obs.append(adapt(load_reference(root, src, ds)))
    obs = pd.concat(obs, ignore_index=True)
    prim = obs[obs.symbol_type != "isin"]
    for code in ("FUT", "OPT"):
        o = prim[prim.type == code]
        tt = [t.name for t in TYPES[code].terms]
        v = scd2(o, tt)
        terms[code] = v
        cur = v.drop_duplicates("instrument_id", keep="last")
        src = o.groupby("instrument_id").source.first().reindex(cur.instrument_id).values
        name = (cur.root + " " + pd.to_datetime(cur.expiry).dt.strftime("%b %Y") +
                ((" " + cur.cp.map({"C": "Call", "P": "Put"}) + " " + cur.strike.map(lambda x: f"{x:g}")) if code == "OPT" else " Future"))
        headers.append(cur.assign(type=code, name=name.values, venue=cur.exchange, source=src))
    xs = obs.groupby(["source", "symbol", "symbol_type", "instrument_id"]).as_of_date.agg(["min", "max"]).reset_index()
    xrefs.append(xs.rename(columns={"min": "valid_from", "max": "valid_to"}))
    for (src, ds) in [("eurex", "daily_settlement"), ("cboe", "spx_settlement"), ("cme", "eod_settlement"),
                      ("nasdaqnordic", "derivatives_settlement")]:
        ref = xs[(xs.source.str.startswith(src + "/")) & (xs.symbol_type != "isin")]
        xrefs.append(ref.assign(source=f"{src}/{ds}").rename(columns={"min": "valid_from", "max": "valid_to"}))

    # -------- header: first/last seen from xref, status
    xref = pd.concat(xrefs, ignore_index=True)
    seen = xref.groupby("instrument_id").agg(first_seen=("valid_from", "min"), last_seen=("valid_to", "max"))
    for k in ("INDEX", "FXPAIR", "RATEIDX"):   # static definitions: one open version from first sighting
        terms[k] = terms[k].assign(version=1, valid_from=terms[k].instrument_id.map(seen.first_seen), valid_to=pd.NaT)
    inst = pd.concat(headers, ignore_index=True).join(seen, on="instrument_id")
    asof = inst.last_seen.max()
    src_asof = xref.groupby("source").valid_to.max()
    inst_src_asof = inst.source.map(src_asof)
    exp = pd.to_datetime(inst.expiry)
    inst["status"] = np.select(
        [exp.notna() & (exp < asof) & (inst.type == "BOND"), exp.notna() & (exp < asof),
         inst.last_seen < inst_src_asof], ["matured", "expired", "missing"], "active")
    inst = inst.sort_values(["type", "instrument_id"]).reset_index(drop=True)
    return dict(instruments=inst, xref=xref.sort_values(["source", "symbol"]).reset_index(drop=True), **{f"terms/{k}": v for k, v in terms.items()})


def validate(u: dict[str, pd.DataFrame]) -> list[str]:
    """Registry conformance + referential integrity. Returns a list of problems (empty = valid)."""
    errs = []
    inst = u["instruments"]
    if inst.instrument_id.duplicated().any():
        errs.append(f"duplicate instrument_id: {inst.instrument_id[inst.instrument_id.duplicated()].tolist()[:5]}")
    unknown = set(inst.type) - set(TYPES)
    if unknown:
        errs.append(f"types not in registry: {unknown}")
    ids = set(inst.instrument_id)
    for k, df in u.items():
        if not k.startswith("terms/"):
            continue
        code = k.split("/")[1]
        try:
            io.coerce(df, VERSIONING + TYPES[code].terms)
        except ValueError as e:
            errs.append(f"{k}: {e}")
        if not set(df.instrument_id) <= ids:
            errs.append(f"{k}: terms for unknown instruments")
        if df.groupby("instrument_id").valid_to.apply(lambda s: s.isna().sum()).ne(1).any():
            errs.append(f"{k}: every instrument needs exactly one open version")
    ul = inst.underlying_id.dropna()
    if not set(ul) <= ids:
        errs.append(f"underlyings not in universe: {sorted(set(ul) - ids)[:5]}")
    x = u["xref"]
    if not set(x.instrument_id) <= ids:
        errs.append("xref points at unknown instruments")
    clash = x.groupby(["source", "symbol"]).instrument_id.nunique()
    reused = clash[clash > 1]
    for (src, sym), _ in reused.items():   # symbol reuse is legal only with non-overlapping validity
        r = x[(x.source == src) & (x.symbol == sym)].sort_values("valid_from")
        if (r.valid_from.values[1:] <= r.valid_to.values[:-1]).any():
            errs.append(f"xref {src} {sym} maps to two instruments at once")
    return errs


def write(u: dict[str, pd.DataFrame], out: Path) -> None:
    base = out / "universe"
    io.write_table(u["instruments"], HEADER, base / "instruments.parquet")
    io.write_table(u["xref"], XREF, base / "xref.parquet")
    for k, df in u.items():
        if k.startswith("terms/"):
            io.write_table(df, VERSIONING + TYPES[k.split("/")[1]].terms, base / f"{k}.parquet")


def register_book(out: Path, code: str, trades: pd.DataFrame, as_of: pd.Timestamp) -> None:
    """Add OTC book trades (one row per trade with header + terms columns) as version 1 of their terms."""
    t = TYPES[code]
    base = out / "universe"
    trades = trades.assign(version=1, valid_from=as_of, valid_to=pd.NaT, type=code, source="book",
                           first_seen=as_of, last_seen=as_of, status="active", venue="OTC")
    io.write_table(trades, VERSIONING + t.terms, base / f"terms/{code}.parquet")
    inst = io.read_table(base / "instruments.parquet")
    inst = pd.concat([inst[inst.type != code], trades[[h.name for h in HEADER]]], ignore_index=True)
    io.write_table(inst, HEADER, base / "instruments.parquet")
