# Risk and Reconciliation

A multi-asset book (EUR, USD, SEK) on a fully synthetic market: full revaluation, risk, and NAV reconciliation.
Design: [SPEC.md](SPEC.md). Open choices: the decisions board `reports/decisions.html` (source `docs/decisions.yaml`, Stage 2 curves and surfaces so far); the rest still in [docs/decisions.md](docs/decisions.md).

## V1

**Exposition standard (every stage).** Each model, fit, check and chart gets a written step-by-step explanation in its report page, in the style of `reports/how_it_works.html`:
- **Why:** the problem it solves, and what goes wrong without it.
- **How:** the mechanics in short concrete steps, with every symbol defined where it first appears and with numbers from this data set.
- **Where it comes from:** the theory, market convention or paper, cited.
- **How the pieces relate:** say when two quantities are views of the same thing (e.g. spot variance \(v_t\) and the forward variance curve \(\xi_t(\tau)\), with \(\xi_t(0) = v_t\)).
- **Page = code:** after writing, check every claim and number against the code and data, fix the page, and list the remaining differences. Anything described but not built is marked as V2.

### Stage 1: Synthetic market and data layer (done)

- [x] Seeded 5-year market (29 Nov 2021 to 27 Nov 2026): 2-factor Bergomi equities with jumps, implied vol surfaces with real SPX smile shapes, policy-driven rates with Nelson-Siegel curves, FX, government bonds, dividends
- [x] Listed options and futures that age to expiry and settle at intrinsic
- [x] 14 mock vendors and 4 exchanges writing raw parquet, with injected quirks (missing days, fat fingers, late corrections, stale prints, holiday republication)
- [x] Canonical layer: contract universe (ids, SCD2 terms, xref), cleaned market tables, fix log
- [x] Market data monitor (`reports/market_data.html`)
- [x] Explainer with every model and chart formula (`reports/how_it_works.html`)
- [x] Contract universe docs (`docs/universe.md`)

### Stage 2: Risk dashboard

- [ ] Curve fitting: OIS discount and IBOR projection curves per currency
- [ ] Surface fitting: SVI-JW per index and day, interpolated and extrapolated in T, butterfly, wing and calendar checks (logged; failing daily and scenario grids repaired by the smallest vega-weighted change in call prices)
- [ ] Pricers: bonds, IRS, BS vanillas, SLV barrier, Bergomi vol swap, variance swap, basket
- [ ] Full revaluation engine: P&L matrix [scenario × instrument]
- [ ] Volatility filtering and fitting: EWMA / GARCH per risk factor, standardised residuals
- [ ] FHS scenario generator: 250-day window, residuals rescaled to today's vol
- [ ] Sensitivities: DV01 (parallel, key rate), delta, gamma, vega buckets, FX delta
- [ ] VaR / ES, Euler contributions by instrument, type and currency
- [ ] Backtesting (Kupiec)
- [ ] Dashboard page
- [ ] Step-by-step exposition for every part (curves and surfaces done in `reports/curves_and_surfaces.html`), checked against the code

### Stage 3: NAV reconciliation and P&L explain dashboard

- [ ] Book: final positions, sizes and terms (B1), trades and cash flows inside the window
- [ ] Daily NAV history with holdings, weights, currency exposure and upcoming events
- [ ] Level 1 decomposition: price, FX, carry, coupons/settlement, cash flow
- [ ] Level 2 factor explain: Shapley over factor groups, greek-based Taylor as cross-check
- [ ] Reconciliation table per day, residual asserted within tolerance
- [ ] Hygiene checks: stale prices, large moves, barrier hits, entries/exits
- [ ] Model reserve column (SLV vs BS barrier, Bergomi vs √variance strike)
- [ ] Linked contributions over MTD and the full window
- [ ] Dashboard page and 2-page write-up
- [ ] Step-by-step exposition for every part, checked against the code

## V2

- [ ] Surface fit: short-end ATM skew that stays finite at T → 0; wing slopes fitted separately from the ATM shape, capped below Lee's bound; event (W-shaped) smiles
- [ ] Curve interpolation: monotone convex (Hagan-West) in place of the cubic spline
- [ ] Bond Z-spreads over OIS per bond (today: government-minus-OIS gap per maturity)
- [ ] OIS front end on central bank meeting dates (needs a generator change)
- [ ] GARCH filtering as a full alternative to EWMA; PCA-based curve shocks
- [ ] Vol surface scores: GJR-GARCH(1,1) per PCA score as a check against the floored EWMA filter
- [ ] Vol charge add-ons beyond the residual: fit error (|vega| × fit RMSE) and a short-option minimum (decision R2)

## Run

```sh
uv sync
uv run python scripts/build_smile_library.py <dir>  # config/real_smiles (one-off; <dir>: raw end-of-day SPX option chains + parity forwards)
uv run python scripts/generate_market_data.py      # data/raw + data/_generator_truth (seeded)
uv run python scripts/build_canonical.py           # data/canonical + docs/universe.md
uv run python scripts/build_market_dashboard.py    # reports/market_data.html
uv run python scripts/build_writeup.py             # reports/how_it_works.html
uv run python scripts/build_curves_surfaces.py     # reports/curves_and_surfaces.html
uv run python scripts/build_decisions.py           # reports/decisions.html (open decisions board, from docs/decisions.yaml)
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
