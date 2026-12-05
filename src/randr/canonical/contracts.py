"""Contract type registry: the single definition of every instrument type the project can hold or observe.

Each ContractType says what its identifier looks like, which terms describe one contract (name, dtype,
unit, meaning), how it lives and dies, where its daily market data lands in the canonical layer and
which model values it. The universe builder validates every terms table against this registry and
docs/universe.md is generated from it, so the documentation cannot drift from the data.
"""
from __future__ import annotations

from dataclasses import dataclass

# dtypes are logical; io.py maps them to Arrow types
DTYPES = {"string", "float64", "int64", "date", "bool", "list<string>", "list<float64>"}


@dataclass(frozen=True)
class Term:
    name: str
    dtype: str
    unit: str
    doc: str
    required: bool = True


@dataclass(frozen=True)
class ContractType:
    code: str
    name: str
    category: str          # reference | listed | cash_bond | otc | cash
    doc: str
    id_pattern: str
    id_example: str
    terms: tuple[Term, ...]
    lifecycle: str
    market_table: str | None   # canonical table holding its daily marks; None = marked to model
    model: str
    sources: tuple[str, ...]   # raw datasets (or 'book') that create instruments of this type


# Columns every instrument has (data/canonical/universe/instruments.parquet)
HEADER = (
    Term("instrument_id", "string", "", "Canonical identifier, deterministic from the terms (see each type)"),
    Term("type", "string", "", "Contract type code (this registry)"),
    Term("name", "string", "", "Human-readable description"),
    Term("ccy", "string", "ISO 4217", "Currency the instrument is priced and settled in"),
    Term("underlying_id", "string", "", "instrument_id of the underlying, if any", required=False),
    Term("venue", "string", "", "Listing exchange, publisher or 'OTC'"),
    Term("expiry", "date", "", "Last trading / maturity date; empty for perpetual references", required=False),
    Term("first_seen", "date", "", "First as_of_date the instrument appears in any source"),
    Term("last_seen", "date", "", "Last as_of_date the instrument appears in any source"),
    Term("status", "string", "", "active | expired | matured | missing (live by its terms but absent from the latest file)"),
    Term("source", "string", "", "Dataset the instrument was created from (source/dataset or 'book')"),
)
# Columns every terms table has in front of its own terms (SCD type 2)
VERSIONING = (
    Term("instrument_id", "string", "", "Key into instruments"),
    Term("version", "int64", "", "1, 2, ... a new version starts whenever any term changes (e.g. a contract adjustment)"),
    Term("valid_from", "date", "", "First as_of_date this version was published"),
    Term("valid_to", "date", "", "Last as_of_date of this version; empty while current", required=False),
)
XREF = (
    Term("source", "string", "", "source/dataset the symbol is used in"),
    Term("symbol", "string", "", "The source's own identifier (ticker, OSI symbol, ISIN, ...)"),
    Term("symbol_type", "string", "", "exchange_symbol | osi | isin | vendor_ticker"),
    Term("instrument_id", "string", "", "Canonical identifier"),
    Term("valid_from", "date", "", "First as_of_date the mapping was seen"),
    Term("valid_to", "date", "", "Last as_of_date the mapping was seen"),
)

_ccy = Term("ccy", "string", "ISO 4217", "Currency")
_ul = Term("underlying_id", "string", "", "Underlying index (INDEX.*)")
_trade = Term("trade_date", "date", "", "Trade date")

TYPES: dict[str, ContractType] = {t.code: t for t in [
    # ------------------------------------------------------------------ reference entities
    ContractType(
        "INDEX", "Equity index", "reference",
        "A published equity price index. Not tradable itself; the underlying of listed and OTC derivatives.",
        "INDEX.<code>", "INDEX.SX5E",
        (_ccy, Term("calendar", "string", "", "Trading calendar code (conventions/calendar.py)"),
         Term("publisher", "string", "", "Index administrator"),
         Term("return_type", "string", "", "price (dividends not reinvested)")),
        "Perpetual.", "index_eod", "Observed (no model)",
        ("stoxx/index_close", "spdji/index_close", "nasdaqnordic/index_close")),
    ContractType(
        "FXPAIR", "FX spot pair", "reference",
        "A currency pair quoted as units of quote currency per one unit of base currency.",
        "FX.<BASE><QUOTE>", "FX.EURSEK",
        (Term("base_ccy", "string", "ISO 4217", "Base currency"), Term("quote_ccy", "string", "ISO 4217", "Quote currency"),
         Term("quote_digits", "int64", "", "Decimals of the market quote")),
        "Perpetual.", "fx_eod", "Observed (no model)", ("fxfeed/spot_snapshot", "ecb/fx_reference")),
    ContractType(
        "RATEIDX", "Interest rate index", "reference",
        "A published rate: a policy rate, an overnight benchmark or a term IBOR fixing. Floating legs reference these.",
        "RATE.<name>[.<tenor>]", "RATE.STIBOR.3M",
        (_ccy, Term("kind", "string", "", "policy | overnight | term"),
         Term("tenor", "string", "", "Fixing tenor ('ON' for overnight and policy)"),
         Term("tenor_years", "float64", "years", "Tenor as a year fraction"),
         Term("administrator", "string", "", "Publisher"),
         Term("day_count", "string", "", "ACT/360 or ACT/365"),
         Term("publication_lag_days", "int64", "business days", "Fixing for day d is published on d + lag")),
        "Perpetual.", "rate_fixings", "Observed (no model)",
        ("riksbank/policy_rate", "riksbank/swestr", "ecb/policy_rates", "ecb/estr", "nyfed/fed_funds_target", "nyfed/sofr",
         "swedbankers/stibor", "emmi/euribor")),
    # ------------------------------------------------------------------ cash bonds
    ContractType(
        "BOND", "Fixed-coupon government bond", "cash_bond",
        "A bullet bond with an annual fixed coupon, redeemed at par. Quoted clean per 100 nominal.",
        "BOND.<issuer>.<maturity YYYYMMDD>", "BOND.SGB.20280512",
        (_ccy, Term("issuer", "string", "", "Issuer code (SGB = Kingdom of Sweden, DBR = Federal Republic of Germany)"),
         Term("coupon", "float64", "decimal", "Annual coupon rate, 0.0075 = 0.75 %"),
         Term("coupon_freq", "int64", "per year", "Coupons per year"),
         Term("issue_date", "date", "", "First settlement date"),
         Term("maturity_date", "date", "", "Redemption date"),
         Term("day_count", "string", "", "Accrual convention"),
         Term("redemption", "float64", "per 100", "Redemption amount per 100 nominal")),
        "Lives from issue to maturity; status 'matured' afterwards. Ages naturally: the 2028 bond is the same bond every day.",
        "bond_eod", "Discounting off the govt curve (+ Z-spread)", ("bondfeed/bond_reference",)),
    # ------------------------------------------------------------------ listed derivatives
    ContractType(
        "FUT", "Listed index future", "listed",
        "A cash-settled exchange-traded future on an equity index. Final settlement = the exchange's settlement price on expiry.",
        "FUT.<root>.<expiry YYYYMM>", "FUT.FESX.202612",
        (_ul, _ccy, Term("exchange", "string", "", "Listing exchange"),
         Term("root", "string", "", "Exchange product code"),
         Term("expiry", "date", "", "Last trading day (third Friday, earlier on an exchange holiday)"),
         Term("multiplier", "float64", "ccy per index point", "Contract value per index point"),
         Term("tick_size", "float64", "index points", "Minimum price increment"),
         Term("settlement", "string", "", "cash")),
        "Listed 9 months before expiry (three quarterlies live), trades daily, settles on expiry, then status 'expired'.",
        "future_eod", "Forward (S e^{(r-q)T})",
        ("eurex/series_reference", "cme/contract_specs", "nasdaqnordic/instrument_list")),
    ContractType(
        "OPT", "Listed index option", "listed",
        "A European, cash-settled exchange-traded option on an equity index. Fixed expiry and strike: it ages every day "
        "until it settles at intrinsic value against the final settlement price.",
        "OPT.<root>.<expiry YYYYMMDD>.<C|P>.<strike>", "OPT.OESX.20261218.P.4500",
        (_ul, _ccy, Term("exchange", "string", "", "Listing exchange"),
         Term("root", "string", "", "Exchange product code"),
         Term("expiry", "date", "", "Last trading day"),
         Term("strike", "float64", "index points", "Exercise price"),
         Term("cp", "string", "", "C (call) or P (put)"),
         Term("exercise", "string", "", "european"),
         Term("settlement", "string", "", "cash"),
         Term("multiplier", "float64", "ccy per index point", "Contract value per index point"),
         Term("tick_size", "float64", "index points", "Minimum price increment")),
        "Expiry listed 3 months (monthly) or 24 months (quarterly) ahead; strikes added as spot moves, never removed; "
        "settles at intrinsic on expiry, then status 'expired'.",
        "option_eod", "Black-Scholes off the generator's vol surface (§B5)",
        ("eurex/series_reference", "cboe/series_list", "nasdaqnordic/instrument_list")),
    # ------------------------------------------------------------------ OTC book trades (registered by the book, B1)
    ContractType(
        "IRS", "Interest rate swap", "otc",
        "Fixed vs floating swap on a term IBOR index.",
        "IRS.<ccy>.<trade no>", "IRS.SEK.0001",
        (_ccy, _trade, Term("effective_date", "date", "", "Accrual start"), Term("maturity_date", "date", "", "Final payment"),
         Term("notional", "float64", "ccy", "Notional"), Term("pay_fixed", "bool", "", "True = we pay fixed"),
         Term("fixed_rate", "float64", "decimal", "Fixed rate"), Term("fixed_freq", "int64", "per year", "Fixed payments per year"),
         Term("fixed_day_count", "string", "", "Fixed leg day count"),
         Term("float_index_id", "string", "", "RATEIDX of the floating leg, e.g. RATE.STIBOR.3M"),
         Term("float_freq", "int64", "per year", "Floating payments per year"),
         Term("float_spread", "float64", "decimal", "Spread over the index")),
        "Booked on trade date, matures on maturity_date.", None, "Multi-curve discounting (§B3)", ("book",)),
    ContractType(
        "BARRIER", "Barrier option", "otc",
        "European option that knocks in (or out) when the underlying closes beyond the barrier.",
        "BARRIER.<underlying>.<trade no>", "BARRIER.SX5E.0001",
        (_ul, _ccy, _trade, Term("expiry", "date", "", "Expiry"), Term("strike", "float64", "index points", "Strike"),
         Term("cp", "string", "", "C or P"), Term("barrier", "float64", "index points", "Barrier level"),
         Term("barrier_type", "string", "", "down-and-in | down-and-out | up-and-in | up-and-out"),
         Term("monitoring", "string", "", "daily_close"), Term("rebate", "float64", "ccy", "Rebate if knocked out"),
         Term("quantity", "float64", "units", "Number of options (ccy per index point)")),
        "Booked on trade date; knock-in state is path-dependent; expires on expiry.", None, "Local-stochastic vol MC (§B5)", ("book",)),
    ContractType(
        "VARSWAP", "Variance swap", "otc", "Pays realised minus strike variance on daily close log-returns.",
        "VARSWAP.<underlying>.<trade no>", "VARSWAP.SX5E.0001",
        (_ul, _ccy, _trade, Term("start_date", "date", "", "First observation"), Term("expiry", "date", "", "Last observation"),
         Term("vega_notional", "float64", "ccy per vol point", "Vega notional"), Term("strike_vol", "float64", "decimal", "Strike in vol terms"),
         Term("annualisation", "int64", "days", "Observations per year (252)"), Term("cap", "float64", "multiple of strike", "Variance cap")),
        "Accrues realised variance from start to expiry.", None, "Static replication (§B5)", ("book",)),
    ContractType(
        "VOLSWAP", "Volatility swap", "otc", "Pays realised minus strike volatility.",
        "VOLSWAP.<underlying>.<trade no>", "VOLSWAP.SX5E.0001",
        (_ul, _ccy, _trade, Term("start_date", "date", "", "First observation"), Term("expiry", "date", "", "Last observation"),
         Term("vega_notional", "float64", "ccy per vol point", "Vega notional"), Term("strike_vol", "float64", "decimal", "Strike vol"),
         Term("annualisation", "int64", "days", "Observations per year (252)")),
        "Accrues realised volatility from start to expiry.", None, "Two-factor Bergomi MC (§B5)", ("book",)),
    ContractType(
        "BASKET", "Basket option", "otc", "Option on a weighted basket of index performances.",
        "BASKET.<ccy>.<trade no>", "BASKET.SEK.0001",
        (_ccy, _trade, Term("underlying_ids", "list<string>", "", "Basket constituents (INDEX.*)"),
         Term("weights", "list<float64>", "decimal", "Constituent weights, summing to 1"),
         Term("initial_levels", "list<float64>", "index points", "Constituent fixings on the strike date"),
         Term("strike", "float64", "decimal", "Strike as a fraction of the initial basket (1.0 = ATM)"),
         Term("cp", "string", "", "C or P"), Term("expiry", "date", "", "Expiry"),
         Term("notional", "float64", "ccy", "Notional"), Term("quanto", "bool", "", "Payout converted at a fixed rate")),
        "Booked on trade date; expires on expiry.", None, "Multivariate MC (§B6)", ("book",)),
    ContractType(
        "CASH", "Cash account", "cash", "Settlement account per currency.", "CASH.<ccy>", "CASH.SEK",
        (_ccy,), "Perpetual.", None, "Nominal", ("book",)),
]}

# Observables that are not contracts: constant-maturity points that never age (the 1M ATM vol is a different
# option every day). They live in canonical tables keyed by a curve/surface id plus a tenor, not by instrument.
OBSERVABLES = {
    "curve_quotes": "Par swap rates, par/zero govt yields per curve_id and tenor (decimal)",
    "vol_surface": "Vendor implied vols on a constant-maturity tenor x spot-moneyness grid (decimal)",
    "implied_dividends": "Vendor implied dividend points per index and calendar year",
}
