# Risk and Reconciliation

## Project overview

**What:** Multi-asset book with full revaluation under rate and vol models → NAV decomposition/reconciliation, risk metrics.

**Pipeline:** Market data → Curves & vol surfaces → Pricing → Scenarios → Revaluation → Risk & P&L explain → Dashboard

**v1 goals**

- Book: ~10 positions: equities, bonds, IRS, vanilla options, barrier option, basket options, variance swap, volatility swap, plus cash accounts per currency (see §B1). No FX forwards in v1: FX exposure is left unhedged and shows up as FX P&L.
- Each vol model prices something only it can price correctly: BS → European vanillas, SLV → barrier, Bergomi → volatility swap (vol-of-vol dependent), multivariate → basket.
- Data: all market data is synthetic: 5 years, generated once with a fixed seed from reasonable, jittered parameters, with no scripted events (extremes arise from the dynamics). Stored as raw parquet written by a data ingester from mock vendor sources, as if it were real data. See §B2.
- Currencies: EUR, USD, SEK
- Models: bootstrapped OIS/swap curve, Black Scholes, SLV, Bergomi (2-factor), multivariate (correlated) model.
- Full revaluation under about 1,250 weighted FHS scenarios (1,000 filtered days plus a 250-day stress window, decided R1)
- Risk: VaR, ES, sensitivities (DV01, delta, gamma, vega), contribution to volatility/ES/VaR per instrument and instrument type
- NAV reconciliation: Shapely like decomposition exposing contributions from FX, price movements, carry, coupons, other things?
- Output: static dashboard: NAV, risk, P&L explain

**Done =** dashboard + 2-page write-up. Deadline: 3 weeks from start.

**Ideas parking:** → IDEAS.md

---

# SPEC.md

## 0. Conventions

| Item                      | Decision        |
| ------------------------- | --------------- |
| Base currency             | SEK             |
| Valuation time / snapshot | 15:00 GMT+1    |
| Calendar(s)               | TARGET, US, Swedish, joint (decided A7) |
| Day count per instrument  | per instrument (decided A7) |
| Rates unit                | decimal / bp    |
| Sign: position            | +long / −short |
| Sign: P&L                 | positive = gain |

> Status: **scaffolding**. Open decisions are listed as `- [ ]` under each section. Tick or replace them with decisions as they are made.

---

# Part A: Dashboard views

## §A1. NAV

*Layout follows the CaseStudy "NAV – Daily" page (`~/CaseStudy`).*

What the view shows: NAV per day = Σ market value over all rows of the daily holdings snapshot (§B1), in SEK, broken down by instrument, instrument type and currency.

- **NAV definition (decided):** NAV_t = Σ_i MV_i,t over every snapshot row, including cash accounts (`CASH.SEK`, `CASH.EUR`, `CASH.USD`, decided E1) and derivative MTMs. Weight = MV / NAV (can be negative for short positions and derivatives).
- [x] History: daily NAV series over the 241-transition window (`2025-12-01` to `2026-11-27`, 242 common business days) stored in `data/derived/explain_l1.parquet` (`explain.l1.run_l1`)
- [x] Display currency: SEK, with local price and FX rate columns per position
- [x] Tables & exposure: daily holdings, weights by instrument/type/currency, net currency exposure (unhedged in V1), and upcoming events rendered on `reports/explain.html` (`explain.diagnostics.daily_payload`, `scripts/build_explain.py`; `tests/test_explain_dashboard.py`)
- [x] Model reserve column: SLV − closed-form BS (`BARRIER`, `+241,164 SEK` at window end), Bergomi − √variance strike (`VOLSWAP`, `+1,488 SEK` at window end) via `bench_local` in `explain_l1.parquet` (`explain.diagnostics.model_reserve`)
- [x] Charts: NAV & cumulative P&L / return series, Level 1 → Level 2 waterfall, and daily reconciliation on `reports/explain.html` (decided A8)

## §A2. P&L explain (reconciliation)

*Calculations follow the CaseStudy holdings decomposition (`~/CaseStudy`); only the math is borrowed, not the code or stack.*

What the view shows: an exact, additive explanation of the change from NAV_{t-1} to NAV_t, per instrument, rolled up by type and currency, with a reconciliation table that must close.

**Level 1: accounting decomposition (model-free, from the snapshots; decided).** Per instrument held at both t-1 and t, contributions in NAV weight (÷ NAV_{t-1}):

| Component | Definition (CaseStudy convention) |
| --- | --- |
| Price | clean weight_{t-1} × local price return × X_t / X_{t-1} (price at the new FX rate, so no FX/price cross term is left over) |
| FX | full weight_{t-1} × FX return (the whole local value, clean + accrued + receivable, revalues with FX) |
| Carry | interest earned = Δ(accrued + receivable) + settled amount, in local ccy, at X_t. For derivatives: accrual on swap legs; theta is *not* here (it is a price effect, split out in level 2) |
| Coupon / dividend settlement | − settled amount: the cash leaving the position. Nets to zero with the matching inflow into the cash account (decided E1: native-currency cash accounts and daily `index_eod.dividend_points` cash) |
| Other | MV_t − (MV_{t-1} + modelled change) when volume is unchanged: the unexplained part |
| Cash flow (not performance) | the same gap when volume changed, plus entries/exits; kept out of contribution |

- Derivatives with near-zero MTM (IRS, variance/vol swaps) use the CaseStudy linear-product form in amounts rather than returns: FX = L_{t-1}·ΔX, price = X_t·ΔL (L = local MTM).
- Receivables: a coupon/dividend first becomes a receivable (MV − clean MV − accrued ≠ 0), then settles into cash. Tracking accrued + receivable together keeps carry correct across payment dates.
- **Reconciliation identity (asserted in code):** `explain.l1.assert_l1_reconciles` checks `|NAV_return - (sum(contrib) + sum(flow))| < 1e-10` on every day (measured max `|other| = 3.06e-17`, max L1 residual `4.50e-16` across 241 transitions in `data/derived/explain_l1.parquet`; `tests/test_explain_l1.py`).

**Level 2: risk-factor split of the price component (model-based).** Built in `src/randr/explain/l2.py` (`decompose_l2_day`, `run_l2`, `check_l2_tolerances`) using factored markets (`fit_curves`, `fit_surfaces`, `assemble_market` in `src/randr/market/market.py`) and `PricingContext(steps=...)` pinning (`data/derived/explain_l2.parquet`, `scripts/run_explain.py`; `tests/test_explain_l2.py`):

- [x] Factors (decided E2): 6 local Shapley groups (`Time`, `Spot`, `Rates`, `Vol`, `ZSpread`, `Div`) + `FX` for composite `BASKET`; `state.fixings`/`state.cash` follow `Time`, `state.var`/`state.knocked` follow `Spot`; correlation (fixed at 2025-12-01 per P4) and monthly Bergomi refits stay out of Shapley (refits go to `unexplained` tagged `refit`); sticky-tenor roll-down holds `t-1` par quotes/vol grid and `z = z_{t-1}` fixed (decided E3)
- [x] Method (decided E2, E4): exact full-revaluation Shapley over each instrument's `ACTIVE` factor groups across all 241 window days, with full SLV recalibration on every active subset and `steps` pinned to `n_{t-1}`
- [x] Unexplained = `Price_L1 − Σ factor_contrib`; per-instrument tolerances `< 0.05 bp` NAV deterministic non-event (measured max `1.73e-14 bp`) and `< 10 bp` NAV MC (measured max `0.397 bp`), with discrete-event tags (`refit`, `knock_in`, `grid_repair`, `step_change`, `trade`, `expiry`; decided E5)
- [x] FX split (decided E2): CaseStudy convention in Level 1 (price at new FX), with FX entering Level 2 Shapley only for composite `BASKET`

**Diagnostics & linking (`src/randr/explain/linking.py`, `src/randr/explain/diagnostics.py`, `reports/explain.html`)**

- [x] Hygiene checks per day: stale prices (2 flat `EQ.SPX` prints), sign flips, large price moves, barrier hits, entries/exits (`hygiene_checks`), plus greek-based Taylor cross-check (`taylor_crosscheck` via `risk.taylor` / `sens.parquet`; `tests/test_explain_dashboard.py`)
- [x] Contribution by instrument, by type, by currency; Carino geometric linking (`carino_factors`, `link_period`) for `%` returns alongside exact cumulative SEK P&L over MTD (`+1,929,580 SEK` / `+1.92%`) and full window (`+2,066,386 SEK` / `+2.06%`; decided E6; `tests/test_explain_linking.py`)
- [x] Reconciliation period (decided E4, E6): daily over the 241-day window, linked into MTD and full window
- [x] Charts & tables (`reports/explain.html`, `reports/explain_writeup.html`, `scripts/build_explain.py`): Level 1 → Level 2 waterfall (`waterfall_summary`), Carino-linked contribution tables, and daily reconciliation table (`reconciliation_table`)

## §A3. Risk

What the view shows: VaR/ES, sensitivities, and the risk contribution of each instrument and instrument type.

- [x] Headline (decided R3, 2026-12-01): 97.5% ES plus the residual add-on is the headline charge, 99% VaR beside it, 1-day horizon; ES97.5/ES99 and the day-over-day jitter of each reported
- [x] Horizons (decided R9): VaR and ES at 1 day and 5 days, the 5-day scenarios by block FHS (overlapping 5-day blocks along the EWMA vol path); the backtest stays 1-day
- [ ] Historical scenario weighting: equal weight, or age-weighted (BRW) / vol-scaled (FHS)?
- [x] Full revaluation is the headline; plain HS beside FHS and a delta-gamma-vega VaR as comparison columns (decided R3)
- [x] Contributions: Euler from ES97.5, each instrument's weighted mean P&L over the tail scenarios (decided R3)
- [x] Sensitivity set (decided R8): DV01 (parallel and key-rate buckets), delta, gamma, vega buckets, FX delta, basket correlation sensitivity; no vanna or volga
- [x] Vega buckets (decided R11): one per grid tenor and moneyness band, by expiry and by strike
- [x] Bump sizes and method: central differences with common random numbers; par 1 bp (DV01 at 0.01 bp), spot, FX and dividends 1%, vol score 0.1, node vega 0.5 vol point, basket correlation ±0.01; vol bumps move PCA scores, so the smile is sticky moneyness
- [ ] Stress scenarios on top of the historical ones (e.g. 2008, 2020 Covid, 2022 rates)?
- [x] Backtesting (decided R4, 2026-12-01): the full engine on the 232 window days with a full lookback, and a cheap proxy (frozen leverage or closed-form BS barrier, book held constant) on every historical day with at least 500 days of lookback (decided 2026-12-04; the live page uses 1,000), proxy minus full engine reported on the overlap (the full-engine run is deferred to V2.16); Kupiec at 99% and 97.5% with Christoffersen, an ES test (Acerbi-Szekely), the expected exception rate computed for R1's stress blend; a per-factor FHS backtest beside it
- [ ] Backtest exceedance plot (V2.17)
- [x] Charts: P&L distribution with VaR/ES markers, one per horizon (R9); contribution bars and sensitivity ladders on `reports/risk.html`

---

# Part B: Building blocks

## §B1. Book / positions

*Snapshot fields follow the CaseStudy holdings data (needed by the decomposition math).*

**Two files (decided structure):**

1. **Instrument / position file** (static terms, config-controlled): instrument_id, name, type, currency, volume/notional, terms (maturity, strike, barrier, coupon, fixed rate, legs, underlyings, observation dates).
2. **Daily holdings snapshot** (generated by the pricer for each valuation date), one row per instrument, with at least the fields the decomposition needs:
   `date, instrument_id, instrument_name, isin, instrument_type, currency, volume, local_price, fx_rate, market_value, clean_market_value, accrued_interest, coupon_pct, weight`, plus model columns (`model`, `model_price_benchmark`, MC standard error).

   Identity checked per row: market_value = clean_market_value + accrued_interest (+ receivable on payment dates).

**V1 book (decided B1, 2026-12-01): rule-based terms from one inception date.** The framework must work whatever the book holds: positions and terms live in the instrument file, and adding, removing or resizing a line changes no model or page code. The book below exercises every model; it is not meant as a faithful portfolio. Every OTC trade starts 1 Dec 2025, one year before the window, with terms set by rule from that day's market; the term sheet and the reasoning are in [the research note](workbench/notes/2026-12-01-book-pricers-risk.md#b1-the-v1-book).

| # | Type code | Instrument | Ccy | Model |
| --- | --- | --- | --- | --- |
| 1 | EQ | Swedish equity / OMXS30 ETF | SEK | Spot |
| 2 | EQ | US equity / S&P 500 ETF | USD | Spot |
| 3 | BOND | Swedish government bond | SEK | Discounting |
| 4 | BOND | EUR bond (Bund or corporate, Z-spread) | EUR | Discounting + spread |
| 5 | IRS | SEK STIBOR 3M swap (pay or receive fixed) | SEK | Multi-curve |
| 6 | OPT | European put on Euro Stoxx 50 | EUR | BS |
| 7 | BARR | Down-and-in put on Euro Stoxx 50 | EUR | SLV |
| 8 | VARSWAP | Variance swap on Euro Stoxx 50 | EUR | Replication |
| 9 | VOLSWAP | Volatility swap on Euro Stoxx 50 | EUR | Bergomi |
| 10 | BASKET | Basket call (Euro Stoxx 50 / S&P 500 / OMXS30), composite | SEK | Multivariate MC |
| – | CASH | Cash accounts SEK, EUR, USD (where coupons, dividends, swap payments and premiums land) | each | Nominal |

- [x] List, sizes and terms (decided B1): NAV 100 MSEK; OTC maturity 2Y (1 Dec 2027); listed OESX 2,300 puts June 2026 and June 2027; SGB 2028, DBR 2032, a 5Y SEK pay-fixed IRS; €20k vega each on the variance and volatility swaps; sizes as in the research note, reviewed against a day-1 table of market values, NAV shares and VaR contributions before they are frozen
- [x] Scripted trades (decided B1): the June 2026 OESX expiry, half the OMXS30 position sold on 1 Jul 2026, the IRS raised by 25 MSEK on 2 Mar 2026
- [x] Inception dates (decided B1): 1 Dec 2025 for every OTC trade, so accrued, realized variance and barrier history exist on day 1
- [x] Terms chosen so that calendar-driven events happen inside the window: an option expiry (`OPT.OESX.20260619.P.2300`), bond coupon payments (`SGB`, `DBR`), IRS resets/payments (`IRS.SEK.0001`, `0002`), and daily ex-dividend dates (`tests/test_book_state.py`). Market-driven events (barrier knock-in, variance spikes) are not forced (decided)
- [x] Basket: composite in SEK, FX passed through, equal weights, strike 100% (decided B1)
- [x] Cash accounts accrue at the OIS overnight rate (decided B1, E1: CASH.SEK at SWESTR, CASH.EUR at ESTR, CASH.USD at SOFR; coupons, IRS payments, option settlements, trades and daily `index_eod.dividend_points * qty` settle in native currency)
- [x] File format and storage for terms and snapshots; canonical column names and units (decided, see *Contract universe* below)
- [x] Barrier terms (decided B1): down-and-in put, strike 100%, barrier at spot minus about 2.5 one-year standard deviations rounded to 5% (75%, 1,706), daily close monitoring, no rebate, €2m notional
- [x] Volatility swap terms (decided B1): same 2Y maturity as the variance swap; long vol swap, short variance swap

### Contract universe (decided, implemented)

Every contract the book can hold, or that the market data refers to, has one row in a security master under `data/canonical/universe/`. It is built by `scripts/build_canonical.py`, and `docs/universe.md` is generated from it on every build.

- **Registry in code** (`src/randr/canonical/contracts.py`): one `ContractType` per type code, holding:
  - category, id pattern, lifecycle, market table, model, the sources that create it;
  - typed `Term`s (name, dtype, unit, meaning, required).
  The registry drives the Parquet schemas, the validation and the docs, so the three cannot drift apart.
- **Types:**
  - INDEX, FXPAIR, RATEIDX (reference)
  - BOND (cash bond)
  - FUT, OPT (listed)
  - IRS, BARRIER, VARSWAP, VOLSWAP, BASKET (OTC, created by `universe.register_book` from the book's trades)
  - CASH
- **Identifiers:** deterministic and readable, the same from any source and any rebuild, e.g.:
  - `OPT.OESX.20261218.P.4500`
  - `FUT.FESX.202612`
  - `BOND.SGB.20280512`
  - `INDEX.SX5E`, `FX.EURSEK`, `RATE.STIBOR.3M`
- **Files:**
  - `instruments.parquet`: common header per instrument. Holds id, type, name, ccy, underlying, first/last seen, status (active, expired, matured, missing).
  - `terms/<TYPE>.parquet`: type-specific terms, SCD2-versioned (`version, valid_from, valid_to`). A change in any term (e.g. a corporate-action strike adjustment) opens a new version, so history is never overwritten.
  - `xref.parquet`: every source symbol mapped to its `instrument_id` with validity dates. This covers exchange symbols, OSI, ISIN and vendor tickers.
- **Listed contracts are created from the exchanges' own series lists** (eurex/series_reference, cboe/series_list, cme/contract_specs, nasdaqnordic/instrument_list). Each list keeps the exchange's native columns in raw; an adapter per exchange maps it to the canonical terms.

## §B2. Market data (fully synthetic, decided)

**Principle (decided):** all market data is synthetic, generated **once** with a fixed seed and never regenerated per run. The project is about the calculations, not data accuracy, but the data must look and behave like real market data. Everything is produced **as market quotes** (index levels, FX fixings, overnight fixings, par rates, bond clean prices, implied vols, dividends), never as model outputs, so a real feed can replace the generator later with nothing downstream changing.

**Timeline (decided):** 5 years of business days (≈ 1,260). Covers the 250-day scenario window, calibration windows and trade inception history.

**No scripted events (decided):** there is no artificial crash, hiking cycle or knock-in. The generator's dynamics only have to be *able* to produce realistic extremes (jumps, vol spikes, curve inversion, negative rates, basis blow-outs); whatever happens in the seeded path is what the book lives through. After generation, an event report lists which edge cases actually occurred (largest daily moves, vol peaks, inversions, negative-rate periods, barrier status).

**Parameters (decided):** reasonable values, drawn once from plausible ranges (seeded) rather than hard-coded round numbers. Slow-moving parameters (swap spreads, tenor basis, dividend yields, correlations) are themselves time-varying with small noise (mean-reverting jitter), so nothing is perfectly constant. The true parameters are stored separately (see storage) for validation only.

### Generator design

| Data | Generation method | Must be able to produce |
| --- | --- | --- |
| Policy rates (Riksbank, ECB, Fed) | Discrete moves on meeting dates (±25 bp, occasionally ±50 bp), move probabilities driven by a latent macro factor; rare inter-meeting moves; no floor at zero | Negative rates, cycles, surprise moves |
| Overnight fixings (SWESTR, €STR, SOFR) | Policy rate + spread + noise; month-end / quarter-end spikes (mainly SOFR) | Spikes, policy steps |
| Government curves (SEK, EUR, USD) | Nelson-Siegel(-Svensson) factors per currency as mean-reverting processes, short end linked to the policy rate, correlated across currencies | Inversion, negative yields, steepening |
| OIS par swap rates | Govt par yield + swap spread per tenor (jittered, widens with stress factor) | Spread moves |
| IBOR par swaps (STIBOR 3M, EURIBOR 6M) and fixings | OIS + tenor basis (≈ 10–30 bp, jittered, jumps with the stress factor); fixing = compounded overnight over the tenor + basis | Basis blow-out |
| Bond clean prices | PV off the govt curve + small idiosyncratic noise | Small non-zero Z-spread |
| Equity indices (Euro Stoxx 50, S&P 500, OMXS30) | Correlated log-returns with variance from a 2-factor Bergomi process (negative spot–vol correlation) + Merton jumps with stochastic intensity linked to the variance level; correlations rise with the variance level | Crashes, vol clustering, leverage effect, correlation breakdown, all emerging rather than scripted |
| Implied vol surfaces | Per index per day: ATM θ(T) from the Bergomi forward variance curve ξ_t(T) + small variance risk premium; smile shape from raw SPX option quotes (OTM mids, implied vol on the put-call-parity forward, no fit; `config/real_smiles`, built by `scripts/build_smile_library.py`), in ATM standard deviations k/√θ, simulated day i ↔ SPX day i end-aligned (2018-09-26 … 2023-12-29), same shape for all indices | Term-structure inversion, realistic skew and wings, day-to-day shape changes |
| Vol-of-vol | The generator's Bergomi parameters (drawn once) | Known truth for the calibration test |
| FX (EURSEK, EURUSD; USDSEK triangulated) | Correlated GBM with stochastic vol + jumps; SEK correlated with equity drawdowns | Sharp SEK moves |
| Dividends | Continuous dividend yield q per index: the index gives up q·dt of its value every day, published as daily dividend points. Consistent with the F = S·e^{(r−q)T} forward used by the vol grid and listed contracts | Price index grows at μ − q |

### Storage: as if ingested from real sources (decided)

The generator acts as a set of **mock vendor sources** (e.g. "central bank", "exchange", "rates vendor", "vol vendor"), each with its own conventions. A **data ingester** pulls from them exactly as it would from a real API and writes the **raw layer as parquet**, untouched:

- Layout: `data/raw/<source>/<dataset>/as_of_date=YYYY-MM-DD/*.parquet` (one partition per ingestion day)
- Raw schema (long format, vendor-like): `as_of_date, value_date, quote_time, source, dataset, ticker, field, tenor, strike, value, unit, currency, ingested_at, batch_id`
- Vendor conventions kept as raw: rates in percent, vols in percent, bond prices clean per 100, FX as market quotes (EURSEK, EURUSD), tenors as strings ("3M", "10Y"), source-specific tickers and timestamps in each source's local time
- Raw quirks the ingester must preserve (not fix): stale quotes on local holidays, the occasional missing day, an outlier / fat-finger print, a late correction (re-sent value with a later `ingested_at`)
- A separate **cleaning / normalization step** reads raw → canonical (decimal units, one business-day grid, canonical tickers, outliers handled, corrections applied, every fix logged)
- Generator truth (seed, drawn parameters, latent factors) is stored outside `data/raw` (e.g. `data/_generator_truth/`) and is only read by validation tests, never by the pipeline

### Mock vendors and datasets (decided, implemented)

25 datasets from 14 mock vendors. Publication times are in the vendor's local zone; each vendor follows its own calendar (SE = Swedish, TARGET, US, VENDOR = publishes every weekday and republishes the prior value on local holidays). T+1 means a fixing for value date *d* is published on the next business day.

| Source | Datasets | Calendar | Publishes | Units as delivered |
| --- | --- | --- | --- | --- |
| riksbank | policy_rate, swestr (T+1), govt_yields | SE | 09:30 / 11:00 / 17:30 | percent |
| swedbankers | stibor | SE | 11:05 | percent |
| ecb | policy_rates, estr (T+1), aaa_yield_curve (T+1), fx_reference | TARGET | 15:00 / 08:00 / 12:00 / 16:00 | percent; FX as quoted |
| emmi | euribor | TARGET | 11:00 | percent |
| nyfed | fed_funds_target, sofr (T+1) | US | 08:00 | percent |
| ustreasury | par_yield_curve | US | 18:00 | percent |
| rateslink | ois_swaps, ibor_swaps | VENDOR | 15:00 Stockholm | percent, tenors as strings |
| bondfeed | bond_reference, govt_bond_prices | VENDOR | 06:00 London / 15:00 Stockholm | clean per 100, accrued |
| stoxx, spdji, nasdaqnordic | index_close, index_dividends | TARGET / US / SE | 17:15–18:30 | index points |
| volfeed | equity_vol_surface, implied_dividends | VENDOR | 15:00 Stockholm | vol in percent, strike in % of spot |
| fxfeed | spot_snapshot | VENDOR | 15:00 Stockholm | bid / mid / ask |

- Raw schema as built: `as_of_date, value_date, quote_time, source, dataset, ticker, field, tenor, strike, value, unit, currency, ingested_at (UTC), batch_id`. A correction is a second file for the same as-of date with batch suffix `-c01` and a later `ingested_at`
- Parameter ranges: `config/generator.yaml`, seed 20261128, 2021-11-29 to 2026-11-27. Drawn values go to `data/_generator_truth/params.json`
- Quirk model: Poisson-many missing days, outliers and late corrections per dataset (mean 2 / 2 / 3 over the history), random stale prints (p = 0.0004 per record), holiday republication by VENDOR-calendar feeds. Every injected quirk is listed in `data/_generator_truth/quirk_log.parquet`, so the checks can be tested against it
- Truth files (validation only): params, latent equity / rates / FX / bond states, ATM vol levels with the SPX shape date (`vol_atm.parquet`), stress factor, policy meetings, quirk log, `event_report.md`
- Commands: `uv run python scripts/generate_market_data.py` (generate and ingest, once), `uv run python scripts/build_market_dashboard.py` (monitor)
- What the seeded path produced (from the event report): SX5E 4239 → 1923 with a −55.7 % max drawdown, SPX −48.2 %, OMXS30 −42 %, 26 jump days; SEK policy 0 → 0.75 % (range −0.75 to 2 %), EUR −0.5 → 0 % (peak 3.25 %), USD 0.125 → 0.875 % (peak 2.375 %); 152 days of negative SWESTR and 45 of negative €STR; EUR 2s10s OIS inverted on 54 days; EURSEK between 9.04 and 10.61

### Market data monitor (decided, implemented)

A static page, `reports/market_data.html`, that looks at the raw layer the way a desk would look at real vendor data before NAV and risk run. It reads `data/raw` only, never the truth files. Code: `src/randr/dashboard/market_data/` (`data.py` loads and checks, `build.py` shapes the series, `template.html` / `style.css` / `app.js` render with Plotly, inlined into one file).

- **Morning check** (landing page): the as-of date and one sentence verdict; a delivery board with one row per feed on a 06:00–02:00 Stockholm timeline, showing the usual arrival window (10th–90th percentile of history), the median, today's first file and a status (on time, late = after p90 + 30 min, missing, not due); issues from the past week; an inventory of every dataset (calendar, publication time, records, and counts per issue kind)
- **Rates**: latest values with 1D / 1W / 1M changes in bp; policy vs. overnight per currency; OIS par curves today vs. 1M and 1Y ago; 2s10s slope; IBOR minus OIS; government curves; 10Y yields
- **Bonds**: monitor table with clean price, change, accrued and a yield solved from the clean price; price history per issuer
- **Equities**: levels rebased, drawdown, 1M ATM implied vs. 21-day realised, rolling 63-day correlation, monthly dividends, implied dividends by year
- **Vol surfaces** (per index): smiles by expiry, ATM term structure today vs. 1M / 1Y ago, ATM history, 3M 90–110 skew, latest surface as a heatmap
- **FX**: levels, realised vol, USDSEK triangulation residual in pips, fxfeed snapshot vs. ECB fix in bp
- **Data quality**: issues by dataset and month, issues by kind per quarter, and a filterable log of every issue

Checks run on the raw layer: missing deliveries (calendar business day without a file), late corrections (value changed by a later batch), suspected outliers (robust z-score on returns that reverts next day), stale prints (value repeats while the series normally moves), holiday republication (vendor repeats values on a day the underlying market was closed, counted once per day per market).

Normalisation used for display, and the rules the cleaning step in §B2 should follow: the latest-ingested value wins; suspected outliers are dropped from charts but kept in the log; SOFR month-end and quarter-end spikes are real and are never cleaned; fixings are plotted by value date.

Presentation: light and dark themes (follows the system, with a toggle that remembers an explicit choice), keyboard-scrollable tables, charts drawn only when scrolled into view, a range selector (3M / 1Y / 3Y / All) per page, and a layout that works on a phone.

### Listed contracts that age (decided, implemented)

Exchange-listed options and futures are fixed contracts that age, not constant-maturity points re-struck every day.

- **Expiries:**
  - Third Friday of the month, moved back to the previous trading day on an exchange holiday.
  - Monthly options are listed 3 months ahead and quarterlies 24 months ahead.
  - Futures: the three nearest quarterlies.
- **Strikes:**
  - Listed on a product grid; a strike is added when it comes within spot × (1 ± h), with h = 0.15 for T ≤ 3M, 0.25 for T ≤ 1Y and 0.40 beyond.
  - Strikes are never delisted before expiry, so a position can always be marked.
- **Daily settlement:**
  - Black on the forward, with the generator's total variance (real-smile shape on the simulated ATM level) at the contract's own remaining T and moneyness, rounded to the exchange tick.
  - On expiry the price is the intrinsic value against the index close.
  - IV is not published below 2 ticks or on expiry day.
- **Raw settlement datasets** (long quote schema; symbology and units as each exchange publishes them):
  - eurex/daily_settlement (OESX, FESX)
  - cboe/spx_settlement (SPX, OSI symbols, IV as a decimal)
  - cme/eod_settlement (ES)
  - nasdaqnordic/derivatives_settlement (OMXS30 options and futures)
- **Generator truth:** `listed_options.parquet` and `listed_futures.parquet` hold the listing calendar.

### Canonical market data (decided, implemented)

Built by `scripts/build_canonical.py` into `data/canonical/market/`. Parquet, zstd, written with pyarrow. Large tables are hive-partitioned by `year=`.

| Table | Key | Content |
| --- | --- | --- |
| option_eod | date, instrument_id | settle_price, implied_vol (decimal) |
| future_eod | date, instrument_id | settle_price |
| bond_eod | date, instrument_id | clean price, accrued, yield |
| index_eod | date, instrument_id | close |
| fx_eod | date, instrument_id | mid (bid/ask where quoted) |
| rate_fixings | date, instrument_id | fixing (decimal) |
| curve_quotes | date, curve_id, tenor | constant-maturity quotes (swaps, govt yields, par yields) |
| vol_surface | date, underlying_id, tenor, moneyness | implied vol (decimal) |
| implied_dividends | date, underlying_id, year | dividend points |

Contracts that age are keyed by instrument. Constant-maturity observables are keyed by curve or underlying plus a tenor, because no contract stands behind them.

**Cleaning rules.** Each applied correction and each dropped print is written to `quality/fixes.parquet`. The rules:

- The latest ingested print wins, which applies late corrections.
- Holiday republications are dropped.
- Spike-and-revert outliers are dropped from time series. SOFR month-end spikes are exempt, because they are real.
- Option chains are checked cross-sectionally:
  - Prices: a butterfly test on adjacent strikes, with a tolerance of 4 ticks + 3%. The sign pattern decides which print is wrong, so its good neighbours are kept.
  - IVs: a point more than a factor 1.5 from its neighbours is dropped.
  - Time-series tests are not used here, because a cheap short-dated option can triple in a day for real.
- Units become decimal.
- Symbols are mapped through `xref`, valid on the as-of date.

On the current data, every injected fat-finger print is caught. About 98% of the dropped option prices are injected quirks.

### Open

- [x] Cleaning step raw → canonical (decimal units, canonical ids), reusing the monitor's checks and logging every fix
- [ ] Generator validation tests against the truth files: curve bootstrap reprices all quotes, USDSEK triangulation, Bergomi calibration recovers the drawn params, checks find the quirks in `quirk_log.parquet`
- [ ] Whether the 250-day scenario window contains a stress period (no forcing, decided): note it in the write-up

### Code architecture (decided A1–A6, 2026-12-01)

- [x] Layout (A1), as built: one package per object under `src/randr/`, imports one way down: `conventions` → `marketdata`/`canonical` → `curves` → `forwards`/`surfaces` → `market`/`book` → `pricing` → `scenarios` → `risk` → `explain` → `dashboard` (pinned by `tests/test_imports.py`). Scripts (`build_derived`, `build_params`, `build_risk`, `build_backtest`, `run_risk`, `run_explain`, the page builders) only read data, call `src/randr` and write
- [x] Flow (A2): pure fit functions (`fit_ois`, `fit_proj`, `fit_svi_jw`, `Surface.from_grid`); `build_market(load_snapshot(t))` makes the `Market`, and a scenario or a sensitivity bump is the same call on a shocked `Snapshot` (`scenarios.shock`), so there is one path from quotes to a price. Level 2 reuses factored `fit_curves`, `fit_surfaces`, and `assemble_market` in `market/market.py`. The daily batch writes fitted parameters and the vol grid history to `data/derived/`; the vol history is read from storage. Tests: `tests/test_market.py`, `tests/test_scenarios.py`, `tests/test_explain_l2.py`
- [x] Snapshot versions (A3): `load_snapshot(t, as_of=None)`, final data by default, point-in-time with `as_of`
- [x] Storage (A4): one parquet table per object under `data/derived/`, read and written only through `canonical/derived.py`: the daily batch (`ois`, `proj`, `svi_jw`, `vol_grid`, `bergomi`, 1,291 days), the risk tables (`pnl`, `base`, `sens`, `backtest`, `backtest_factor`, `backtest_smoke`), and the Stage 3 explain tables (`explain_l1`, `explain_l2`, 241 transitions / 3,615 rows). Each table stores a key over the code of the packages it depends on (`DEPS`) plus its inputs (`INPUTS`: `uv.lock`, stored market tables, and for risk/explain tables the config and book files); `read` refuses a mismatch, and `tests/test_derived.py` checks `DEPS` against the import graph. `vol_scores` is not stored (recomputed by `vol_pca`)
- [x] Conventions (A5): real market conventions in a conventions module; the generator is updated to price quotes with it, and the data regenerated
- [x] Explainer constants (A6): example settings (the put's strike and notional, α, τ, quote noise) stay in the page text

## §B3. Curves

- [x] Curve set (decided C1, 2026-12-01): OIS per currency, EURIBOR 6M and STIBOR 3M projection curves; USD single-curve (no SOFR projection curve)
- [x] Collateral (decided C1): each cash flow discounted on its own currency's OIS curve; no cross-currency basis in v1
- [x] Bootstrap (decided C2): global Newton on all pillars at once
- [x] Interpolation (decided C3): monotone convex (Hagan-West), continuous positive forwards
- [x] Turn of year (decided C4): ignored, no jump
- [x] Bonds (decided C5): OIS + one Z-spread per bond that reprices its dirty price; the spread is the bond's risk factor, shocked from its own history
- [x] Curve shocks (decided C6): day h's par quote changes in absolute bp, FHS-rescaled, then re-bootstrap; IBOR quotes take the same day, so the basis moves as it did
- [x] Equity forward (decided C7): discrete dividends from implied dividend points per calendar year with a monthly profile; futures as a check
- [x] Dividend shock (decided C8): own factor, relative change of the implied points per year, drawn on the same day as spot
- [x] Conventions table (decided A7, 2026-12-01): OIS ACT/360 annual both legs, T+2, payment lag; EURIBOR 6M fixed 30/360 annual, float ACT/360 semi-annual; STIBOR 3M fixed 30/360 annual, float ACT/360 quarterly; bonds ACT/ACT ICMA; schedules backward from maturity with a short front stub; modified following
- [x] Library: own implementation (no QuantLib), in `conventions/` and `curves/`. Tests: `tests/test_conventions.py`, `tests/test_curves.py` (par quotes reprice below 0.01 bp; zeros match the generator's truth within 0.1 bp from 3M and 0.5 bp at 1W and 1M, see V2.13; par DV01 from the Newton Jacobian equals bump-and-refit to 1e-6)

## §B4. Vol surfaces

- [x] Parametrization (decided S1, as built in `surfaces/svi.py` and `surface.py`): SVI-JW per expiry (v, ψ, p, c, ṽ), each fitted freely, least squares in vol, warm-started from the previous day; no penalty or constraint beyond the region where JW maps to raw SVI. eSSVI is fitted alongside on the page as a comparison only. (An arbitrage-free B-spline correction on top of SVI-JW, one LP per day, was built and removed on 2026-11-30: it cut the fit error to the quote noise but added a second solver; the grid repair keeps the grids arbitrage-free.)
- [x] Arbitrage: inside the quotes, Durrleman g(k) and slice crossing are measured on dense strikes and logged per day, not enforced (SVI-JW fails one of them on about a quarter of days, mostly crossings where the quotes themselves cross); outside, controlled reading makes wings and calendar safe; every daily grid and every scenario grid (5×25) is checked on call prices and repaired when it fails, so history and scenarios are arbitrage-free on the grid; both the daily checks and the scenario counts are logged (decided S4, 2026-12-01)
- [x] Fit inputs (decided S3): vendor grid, vega weights, 1W down-weighted; listed option settles are an out-of-sample check
- [x] Interpolation and extrapolation: in strike, SVI between the outer quotes, then linear in w with the edge slope capped to [−2, 0] / [0, 2] (Lee) and also to the secant over the outer 25% of the quoted range when that is flatter (`EDGE_FRAC`; added after one rising last quote on 12 Nov 2025 gave local vols in the hundreds; the price is a worse refit, median stored refit error 26 vol bp, tolerance `REFIT_TOL` 45 bp); in time, each slice lifted to the running max of earlier slices at the same k, then w linear in T; before the first expiry w ∝ T; past the last, the last forward variance continues (floored at 0)
- [x] Local vol extraction (decided P1, 2026-12-01): SVI-JW refitted on today's grid and on each repaired scenario grid, Dupire (Gatheral's total-variance form) on the slices; the join in T (∂w/∂T jumps at each tenor) is set in the brief; a slice whose refit fails Durrleman's check is replaced by an eSSVI fit of that row (decided P5, 2026-12-02). Revision check: V2.10
- [x] Scenario dynamics (decided S2, S5): sticky moneyness. Each day's SVI-JW fit is read onto a grid of `ln w` at 5 tenors (1M, 3M, 6M, 1Y, 2Y) × 25 nodes: 17 core nodes in standardised moneyness `x = ln(K/F) / (0.2 √T)`, `x = -2 … 2` (step 0.25, so the call side where the smile turns up is included), so `k = 0.2 √T x` differs by tenor; plus 4 wing nodes each side, evenly spaced in `k` out to 60% and 140% of forward or to `x = ∓2.5`, whichever is wider (added 2026-11-30: the core alone spans only 89–112% at 1M, so quoted wing strikes took the shock of the outermost node). Factors: the first PCA scores of daily `Δ ln w` that together explain 95% of variance over the lookback, at most 8 (eigenvectors from the lookback; changed 2026-11-30 from "at least 1% each, at most 4", which left about a fifth of the variance in the residual); the residual is not shocked and is charged as an add-on. Scenario grid `W0 · exp(E f)`, no SVI refit in the shock itself. Grids failing the call-price checks (monotone, convex, slope in [−1, 0], above intrinsic at every node, calendar at fixed k) are repaired by the smallest vega-weighted L1 change in call prices (one LP per failing grid), daily history grids before the PCA and scenario grids before pricing (decided M1, 2026-12-01; on 2026-11-30 the repair had been deferred, reinstated because the barrier's SLV needs a clean grid in every scenario). For the barrier's local vol each repaired scenario grid is then refitted with SVI-JW (decided P1).
- [x] Maturities (decided S6): book maturities stay within the 2Y grid

## §B5. Equity / vol models (BS, SLV, Bergomi)

Each model has an instrument that actually needs it (decided):

| Model | Prices | Why a simpler model is not enough |
| --- | --- | --- |
| Black-Scholes + implied vol surface | European vanilla option | Not needed: the surface vol at (K, T) gives the market price by construction |
| Static replication (no model) | Variance swap | Model-free given the smile; its term structure also gives the initial forward variance curve ξ₀(t) for Bergomi |
| SLV (Heston + leverage function) | Barrier option | Price depends on the joint distribution over time, not only on the vanillas; LV and SV fit the same vanillas and disagree on the barrier. Closed form BS (Reiner-Rubinstein) uses one σ and cannot match the vol at both the strike and the barrier |
| Bergomi (2-factor) | Volatility swap | Fair strike = √(variance strike) − convexity adjustment, which is driven by vol-of-vol; the vanillas don't pin this down |
| Multivariate (correlated) | Basket option | Depends on correlation (see §B6) |

- [x] Black-Scholes: closed form for vanillas (`pricing/black.py`), used for greeks and as the baseline. Test: `tests/test_pricing.py` (hand value, put-call parity 1e-10)
- [x] SLV calibration (decided P2, 2026-12-01): Guyon and Henry-Labordère particle method, daily steps, binned E[V | S], common random numbers across scenarios and bumps; ρ and ξ from the history estimates of decided P3 (mapping from Bergomi stated in the build), mixing fraction η fixed by hand with the pure local-vol price (η = 0) beside it; paths set so the barrier's scenario-P&L standard error is below 2% of its ES contribution; budget about 15 minutes a day on 12 cores. Walkthrough: [SLV particle method](workbench/notes/2026-12-01-slv-particle-method.md)
- [x] SLV numerics (decided P2): Monte Carlo with daily steps, matching the daily-close monitoring
- [x] SLV validation: on a flat surface with η = 0 the barrier is within 3 standard errors of Reiner-Rubinstein with BGK shift; the calibrated model reprices the grid's vanillas within 0.4 vol points (`tests/test_slv.py`). About 3.7 s per scenario (refit, calibrate, price); 32,768 paths keep the barrier's scenario-P&L standard error at 0.25% of its ES contribution
- [x] Bergomi parameters (decided P3, 2026-12-01): k₁, k₂, θ, ρ₁₂ estimated once from the fitted surface's ATM forward-variance history before 1 Dec 2025; ν and ρ_sv re-estimated monthly on the 1,000-day lookback; checked against the generator's truth; ξ₀(t) from the variance swap strip. Possible revision: V2.11
- [x] Bergomi validation: ν → 0 gives √(variance strike) exactly; the estimator recovers the generator's constants on 3,000 simulated days (`tests/test_bergomi.py`). On the fitted surfaces ρ₁₂ comes out at its bound (flag for V2.11)
- [ ] Alternative Bergomi instrument: forward-start ATM option (forward smile) instead of, or in addition to, the vol swap?
- [x] Recalibration under scenarios (decided M1, M2, 2026-12-01): SLV local vol and leverage function recalibrated on each (repaired) scenario grid. Bergomi vol-of-vol held fixed (re-estimated monthly from history, decided P3; not shocked), ξ₀ from the shocked grid
- Vol-of-vol as its own risk factor: V2.8
- [x] Model reserve on the dashboard (`explain.diagnostics.model_reserve` using `bench_local` stored in `explain_l1.parquet`, rendered on `reports/explain.html`; `tests/test_explain_dashboard.py`): barrier (`SLV − closed-form BS`, `+241,164 SEK` at window end), vol swap (`Bergomi − √variance strike`, `+1,488 SEK` at window end)

## §B6. Multivariate / correlation model

- [x] Purpose: basket option pricing (`pricing/basket.py`: Sobol and antithetic MC with the geometric basket as control variate; a one-asset basket equals Black-Scholes within 3 standard errors, `tests/test_pricing.py`)
- [x] Choice (V1): correlated GBM with each asset's vol at one strike and a constant correlation matrix; the board question on basket correlation was dropped on 2026-12-01 in favour of this. Richer basket models: V2.5
- [x] Correlation (decided P4): 250-day EWMA of daily log returns, PSD by eigenvalue clipping, held fixed in scenarios

## §B7. Pricing

Per instrument class (v1 production choice first, alternatives in brackets):

| Instrument | Model / method | Numerics | Market data needed for (re)valuation | Output units |
| --- | --- | --- | --- | --- |
| Equity | S × qty × FX | Closed form | Spot price, FX spot (local ccy → SEK), dividends (ex-date between T-1 and T for P&L explain) | SEK |
| Bond (fixed, bullet) | Σ CF·D(t), D from discount curve + Z-spread | Closed form | Discount curve (govt or OIS) in bond ccy, Z-spread / credit spread (calibrated to market clean price), accrued interest schedule, FX spot | SEK; clean/dirty price, yield |
| IRS (fixed vs. float) | Multi-curve: OIS discounting, IBOR/RFR projection | Closed form (Σ fixed CFs vs. projected float CFs) | OIS curve (discounting), projection curve (EURIBOR 6M / STIBOR 3M / SOFR), last fixing for the current float period, FX spot | SEK; par rate, PV01 |
| Vanilla equity option (European) | Black-Scholes with vol from the surface (strike/expiry) | Closed form | Spot, implied vol surface (vol at K, T), discount curve, dividend yield / discrete dividends (or forward from put-call parity), FX spot | SEK; greeks per unit |
| Barrier option (e.g. down-and-in put, daily monitored) | SLV [benchmark: Reiner-Rubinstein closed form BS with BGK shift] | Monte Carlo, particle-method calibration (decided P2; daily steps, common random numbers) | Spot, full implied vol surface (→ local vol), SLV params (Heston + leverage function), discount curve, dividends, past fixings (has the barrier already been hit?), FX spot | SEK; greeks per unit |
| Basket option | Multivariate GBM with per-asset vol at basket-equivalent strike [benchmark: moment matching (Lévy / Gentle) closed form; SLV marginals + copula] | Monte Carlo (Sobol + antithetic, control variate = geometric basket closed form) | Spots of all constituents, implied vols per constituent (at relevant strike), correlation matrix, discount curve, dividends per constituent, FX spots (+ FX vol and equity-FX correlation if quanto) | SEK |
| Variance swap | Static replication (Carr-Madan log-contract strip) for fair strike; MTM = accrued realized variance + remaining fair variance | Numerical integration over the OTM option strip (closed form given the surface) | Full smile of the vol surface to maturity (OTM puts and calls), discount curve, forward / dividends, realized daily returns since start (accrued variance), FX spot | SEK; vega notional, variance notional |
| Volatility swap | 2-factor Bergomi, ξ₀(t) from the variance swap strip [benchmark: √(variance strike) without convexity adjustment] | Monte Carlo | Full vol surface (for ξ₀ via replication), Bergomi params incl. vol-of-vol (calibrated to the synthetic surface history), discount curve, realized returns since start, FX spot | SEK; vega notional |
| Cash account | Nominal × FX (+ overnight accrual if chosen) | Closed form | FX spot, overnight rate | SEK |
| FX (conversion) | Spot conversion to SEK | Closed form | EURSEK, USDSEK spot (EURUSD as a consistency check) | SEK |

- [x] Production vs. benchmark model per row, as built: the production model is the first named in each row; the benchmark is kept as a column of the book values (`bench_*`) where one exists. Modules in `pricing/` (`closed.py`, `black.py`, `varswap.py`, `basket.py`, `slv.py`, `bergomi.py`, `book.py`); positions and scripted trades in `book/`. NAV on 1 Dec 2025 is 100 MSEK on the benchmark values and 99,998,859 with the models (`tests/test_pricing.py`)
- [x] Coupons, swap payments, option expiries, trades, and daily `index_eod.dividend_points` settle into native-currency cash accounts (`CASH.SEK`, `CASH.EUR`, `CASH.USD`) via `book.state.position_flows` (`E1`, `tests/test_book_state.py`); `risk.backtest.period_cash` delegates to `book.state.period_flows` for `t < book.inception` and returns `0.0` for `t >= book.inception` (`tests/test_backtest.py`)
- [x] MC settings: fixed seed and common random numbers across scenarios and bumps; barrier 32,768 paths, 504 daily steps, 60 bins
- [ ] Barrier greeks near the barrier: smoothing / larger bumps / pathwise with Brownian bridge
- [x] Greeks: bump-and-revalue with central differences and common random numbers (`risk/sensitivities.py`); the BS analytic delta is the test reference
- [ ] Vanilla options: European only in v1?
- [ ] Variance swap: cap? Treatment of the strike gaps / wing extrapolation in the replication

## §B8. Scenarios

- [x] Risk factors, as built (`scenarios/factors.py`): equity spots, EURSEK and USDSEK, par quotes per curve and tenor, dividend points per year, bond Z-spreads, vol-grid PCA scores per index; correlation is fixed (P4); a factor with no history moves 0
- [x] Shock type per factor: log returns for spots and FX, absolute changes for par rates and Z-spreads, relative for dividend points, PCA scores for vol; FHS rescaling to today's vol, the floor applied to every factor (`scenarios/fhs.py`)
- [x] Window (decided R1): 1,000 filtered days plus the 250-day stress window, every factor
- [x] Holidays (decided R6): one union business-day grid; a closed market carries its move to its next open day
- [x] FX (decided R5): EURSEK and USDSEK shocked by log returns, EURUSD derived; the NAV converts at the ECB reference (decided R10; the check against the snapshot is V2.12)
- [x] Vol surface scores: EWMA λ = 0.94 per score, floored at the 25th percentile of its own EWMA path over the lookback; 1000-day lookback; 75% filtered days, 25% the 250-day window with the highest mean 1M ATM vol (unfiltered); weighted 97.5% ES and 99% VaR (decided R3). GJR-GARCH(1,1) per score as a check of the filter: V2.4.
- [x] One lookback for all factors (decided R1, 2026-12-01): every factor filtered with floored EWMA over the same 1000 days, with the same stress window and 75/25 blend
- [x] Vol add-on: residual (97.5% quantile of first-order P&L on the PCA residual), added to ES97.5 (decided R3)
- Vol add-ons for fit error and a short-option minimum (decided R2): V2.6
- [x] Shocks applied to today's market (`scenarios/shock.py`: `Scenarios(snap, horizon)`, horizons 1 and 5, 1,246 scenarios, weights sum to 1, stress share 0.25; `tests/test_scenarios.py`, `tests/test_factors.py`)

## §B9. Revaluation engine

- [x] Full revaluation of 13 positions × 1,246 scenarios (decided R1) in `risk/reval.py`, 12 workers, about 1.1 to 1.6 s a scenario (25 to 35 min a horizon); the zero-shock row is zero and the same scenario twice gives the same P&L (`tests/test_reval.py`, slow)
- [x] Rebuild curves and surfaces from shocked inputs in every scenario (decided R7)
- [x] Performance (decided M1, P1): the barrier is recalibrated on every repaired scenario grid (SVI-JW refit and Dupire in `surfaces/localvol.py`, 3.7 s each); the runs take the minutes above. Plain historical simulation by full revaluation is V2.14
- [x] Output: the P&L matrix [scenario × position] and the base values are the derived tables `pnl` and `base` (`reval.read(t, horizon)`), so risk and attribution both read it
- [x] Instantaneous shocks, no 1-day roll; carry is in the explain (decided R7)

## §B10. Risk & P&L explain engine

- [x] VaR/ES and contributions from the P&L matrix: `risk/measures.py` (weighted ES and VaR), `risk/contrib.py` (Euler by position, type, currency; sums to ES to 1e-10), `risk/addon.py` (residual add-on), `risk/taylor.py` (second-order comparison column; overstates FHS ES97.5 by 25%, a rough bound), `risk/sensitivities.py` (stored as `sens`), `risk/backtest.py`. Tests: `tests/test_risk.py`, `tests/test_backtest.py`. Page numbers, 1 Dec 2025 book: 1-day ES97.5 858,389 SEK, VaR99 833,145, add-on 90,024; 5-day ES97.5 about 1.72 MSEK
- [x] Level 1 decomposition (`src/randr/explain/l1.py`, `data/derived/explain_l1.parquet`): CaseStudy formulas (`price` / `fx` / `carry` / `settle` / `flow` / `other`) across 241 transitions (`2025-12-02` to `2026-11-27`), max `|other| = 3.06e-17` (`tests/test_explain_l1.py`); Carino linking (`src/randr/explain/linking.py`, `tests/test_explain_linking.py`)
- [x] Level 2 (`src/randr/explain/l2.py`, `scripts/run_explain.py`, `data/derived/explain_l2.parquet`): exact Shapley over active factor groups (decided E2, E3, E4; 6 local groups + `FX` for `BASKET`, sticky-tenor roll-down via `market.assemble_market`, `steps` pinning, 241-day history with full SLV recalibration on every subset; `tests/test_explain_l2.py`)
- [x] Reconciliation table per day (`explain.l1.assert_l1_reconciles`, `explain.l2.check_l2_tolerances`, `explain.diagnostics.reconciliation_table`): asserted in code (decided E5: Level 1 `< 1e-10`, measured `4.50e-16`; Level 2 `< 0.05 bp` deterministic non-event, measured `1.73e-14 bp`, and `< 10 bp` MC, measured `0.397 bp`; `tests/test_explain_dashboard.py`)
- [x] Euler risk contribution by position, type and currency, from ES97.5 (decided R3), on the full-reval FHS scenarios (R1) (`risk/contrib.py`)

## §B11. Dashboard / output

- Decided for market data: the monitor in §B2 is a static HTML page (Plotly, one self-contained file built by a script). The §A1–§A3 views should reuse its look, theme handling and build pattern

- [x] Tooling: self-contained static HTML built by scripts; the risk dashboard draws its charts as inline SVG from Python, the other pages use Plotly
- [x] One page per stage, in RandR's look (decided A8, `docs/style.md`, `dashboard/style.py`, `dashboard/css/`): Stage 2's is `reports/risk.html` + `reports/risk_writeup.html`; Stage 3's is `reports/explain.html` + `reports/explain_writeup.html` (built by `scripts/build_explain.py` from `explain_l1` and `explain_l2` via `explain.diagnostics`, using `style.css("randr", "explain")`). Figures are cached (`build_risk.py`, `build_curves_surfaces.py`) and keyed on the model code, so text edits reuse the cache. Tests: `tests/test_style.py`, `tests/test_cache_key.py`, `tests/test_explain_dashboard.py`
- [ ] Refresh: a single script regenerates everything from a market data snapshot

## §B12. Validation & testing

- [x] Pricer unit tests against textbook and hand values (BS, bond at its Z-spread, IRS at par = 0, variance swap replication, RR+BGK): `tests/test_pricing.py`
- [x] Curve repricing test: every par quote reprices below 0.01 bp (about 1e-10 measured): `tests/test_curves.py`
- [x] MC standard error: basket against Black-Scholes within 3 standard errors; the barrier's scenario-P&L standard error below 2% of its ES contribution (`tests/test_pricing.py`, `tests/test_reval.py`)
- [x] Greek check: bump delta of a put equals the Black-Scholes delta (1e-3); key-rate DV01s sum to the parallel DV01 (`tests/test_risk.py`)
- [x] P&L explain residual within tolerance (decided E5: Level 1 `< 1e-10`, measured max `|other| = 3.06e-17` / residual `4.50e-16`; Level 2 `< 0.05 bp` deterministic non-event, measured `1.73e-14 bp`, and `< 10 bp` MC, measured `0.397 bp`; `tests/test_explain_l1.py`, `tests/test_explain_l2.py`)
- [x] VaR/ES backtest (decided R4): code, tests and the per-factor FHS backtest (703 days, 112 factors) built. The proxy (closed-form barrier, book held constant) and the full engine come from one pass per day, measured at 19 to 23 minutes a day on 12 cores, so the full run (about 10.6 days) is V2.16; V1 shows a 15-day smoke run at VaR95 and VaR90 (0 exceptions each, Kupiec p 0.268 and 0.097). Tests: `tests/test_backtest.py`

## §B13. Tech stack & project structure

- Decided: Python, numpy, pandas, scipy, plotly. No QuantLib: conventions, curves and pricers are written in-house
- Open choices with background and options: [workbench/decisions-legacy.md](workbench/decisions-legacy.md)
- [x] Repo layout (decided A1): one package per object under `src/randr/`; see the README Layout
- [ ] Config: YAML for book, conventions and scenario settings

## §B14. Write-up (2 pages)

- [x] Structure: setup & data (`reports/how_it_works.html`) → models & risk (`reports/curves_and_surfaces.html`, `reports/risk_writeup.html`) → NAV & P&L explain (`reports/explain_writeup.html`) → limitations (deferred items in `## V2` below)
- [x] Which charts and tables go in from the dashboard (`reports/risk_writeup.html`, `reports/explain_writeup.html`; `tests/test_explain_dashboard.py`)

## V2

Every V2 item lives here and only here, with a stable id. Other files cite the id ("V2.7"), never their own list. A new item takes the next number; ids are never reused.

- [ ] V2.1 Surface fit: short-end ATM skew that stays finite at T → 0; wing slopes fitted separately from the ATM shape, capped below Lee's bound; event (W-shaped) smiles. Aimed at the 1W misfit
- [ ] V2.2 OIS front end on central bank meeting dates (needs a generator change)
- [ ] V2.3 GARCH filtering as a full alternative to EWMA (V1 fits GARCH(1,1) alongside as a diagnostic); PCA-based curve shocks
- [ ] V2.4 Vol surface scores: GJR-GARCH(1,1) per PCA score as a check against the floored EWMA filter (mean reversion, leverage effect)
- [ ] V2.5 Basket model: V1 is correlated GBM with each asset's vol at one strike; look at a Gaussian/t copula over SLV or local-vol marginals, or a multi-asset LV
- [ ] V2.6 Vol charge add-ons beyond the residual: fit error (|vega| × fit RMSE) and a short-option minimum of 0.5% of short notional (decided R2)
- [x] V2.7 Refit SVI on each scenario grid: moved into V1 (decided P1, 2026-12-01)
- [ ] V2.8 Vol-of-vol as its own risk factor for the vol swap (daily change of a rolling estimate; decided M2 holds it fixed in V1). Check first whether its daily changes are more than estimation noise
- [ ] V2.9 Dividends: Buehler's cash-to-proportional blend (a time-dependent mix of sticky cash and proportional) as a way to move dividends with spot
- [ ] V2.10 Local vol construction: revisit decided P1 (SVI-JW refit on each scenario grid, Dupire on the slices) against Andreasen-Huge on the grid's call prices and Dupire on a smoothly interpolated grid; compare negative or floored local variance, fit misses and the grid repricing error under the daily SLV scheme on the repaired scenario grids
- [ ] V2.11 Bergomi parameters: revisit decided P3 (shape once, ν and ρ_sv monthly) against reviewed fixed values with the estimator run quarterly as a monitor, or a full rolling estimate; decide on the surface-ATM fit and the no-jump regeneration
- [ ] V2.12 NAV FX fixing: check the ECB reference (decided R10) against the end-of-day snapshot, and size the timing residual it leaves in the explain
- [ ] V2.13 OIS spot stub: no quote fixes the curve over the two days to spot, so 1W and 1M zeros miss the generator's by up to 0.3 bp (tests hold them to 0.5 bp). Check whether a T/N or overnight instrument from the fixing should pin it; needs the generator's fixing consistent with its curve (up to 33 bp apart today)
- [ ] V2.14 Plain historical simulation by full revaluation of the whole book (R3's side column is a Taylor approximation of it: it overstates FHS ES97.5 by 15%, so it is a rough bound); `run_risk.py --plain-hs` revalues the barrier alone. About an hour per horizon on 12 workers, stored beside `pnl`
- [ ] V2.15 Fallback for a failed refit: check whether Fengler's (2009) arbitrage-free smoothing spline on call prices should replace the eSSVI fallback (decided P5), against eSSVI on the fallback count, the refit error of the fallback slices and the local vol they give, on the repaired scenario grids
- [ ] V2.16 Full backtest run: the full engine on the 232 NAV-window days (measured in part 8: about 19 min a window day and 23 min a proxy day on 12 cores, so about 10.6 days for all 703 days; resumable per day) and the proxy minus full engine on the overlap (decided R4). V1 ships the backtest code and tests, the per-factor FHS backtest and the measured per-day cost
- [ ] V2.17 Backtest exceedance plot on the risk page: the book's daily exceptions against VaR over time (the series exists only for the 15-day smoke run until V2.16 runs the full backtest).
