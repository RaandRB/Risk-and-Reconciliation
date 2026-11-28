# Risk and Reconciliation

A multi-asset book (EUR, USD, SEK) on a fully synthetic market: full revaluation, risk, and NAV reconciliation.
Design decisions and open questions live in [SPEC.md](SPEC.md).

## Stages

### V1: Synthetic market and data layer (done)

- [x] Seeded 5-year market (29 Nov 2021 to 27 Nov 2026): 2-factor Bergomi equities with jumps, SSVI surfaces, policy-driven rates with Nelson-Siegel curves, FX, government bonds, dividends
- [x] Listed options and futures that age to expiry and settle at intrinsic
- [x] 14 mock vendors and 4 exchanges writing raw parquet, with injected quirks (missing days, fat fingers, late corrections, stale prints, holiday republication)
- [x] Canonical layer: contract universe (ids, SCD2 terms, xref), cleaned market tables, fix log
- [x] Market data monitor (`reports/market_data.html`)
- [x] Explainer with every model and chart formula (`reports/how_it_works.html`)
- [x] Contract universe docs (`docs/universe.md`)

### V2: Risk dashboard

- [ ] Curve fitting: OIS discount and IBOR projection curves per currency, bond Z-spreads
- [ ] Surface fitting: SSVI per index and day, arbitrage checks
- [ ] Pricers: bonds, IRS, BS vanillas, SLV barrier, Bergomi vol swap, variance swap, basket
- [ ] Full revaluation engine: P&L matrix [scenario × instrument]
- [ ] Volatility filtering and fitting: EWMA / GARCH per risk factor, standardised residuals
- [ ] FHS scenario generator: 250-day window, residuals rescaled to today's vol
- [ ] Sensitivities: DV01 (parallel, key rate), delta, gamma, vega buckets, FX delta
- [ ] VaR / ES, Euler contributions by instrument, type and currency
- [ ] Backtesting (Kupiec)
- [ ] Dashboard page

### V3: NAV reconciliation and P&L explain dashboard

- [ ] Book: final positions, sizes and terms (B1), trades and cash flows inside the window
- [ ] Daily NAV history with holdings, weights, currency exposure and upcoming events
- [ ] Level 1 decomposition: price, FX, carry, coupons/settlement, cash flow
- [ ] Level 2 factor explain: Shapley over factor groups, greek-based Taylor as cross-check
- [ ] Reconciliation table per day, residual asserted within tolerance
- [ ] Hygiene checks: stale prices, large moves, barrier hits, entries/exits
- [ ] Model reserve column (SLV vs BS barrier, Bergomi vs √variance strike)
- [ ] Linked contributions over MTD and the full window
- [ ] Dashboard page and 2-page write-up

## Run

```sh
uv sync
uv run python scripts/generate_market_data.py      # data/raw + data/_generator_truth (seeded)
uv run python scripts/build_canonical.py           # data/canonical + docs/universe.md
uv run python scripts/build_market_dashboard.py    # reports/market_data.html
uv run python scripts/build_writeup.py             # reports/how_it_works.html
uv run pytest
```

`data/` and `reports/` are generated and not tracked.

## Layout

```
config/       generator parameters
src/randr/
  marketdata/ simulation, mock vendors, ingester, raw-data checks
  canonical/  contract universe and cleaned market tables
  dashboard/  market data monitor
scripts/      entry points
tests/
```
