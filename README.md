# Risk and Reconciliation

A multi-asset book (EUR, USD, SEK) on a fully synthetic market: full revaluation, risk, and NAV reconciliation.
Design: [SPEC.md](SPEC.md). Open choices: the Decisions tab of the dashboard, `workbench` (source `docs/decisions.yaml`, Stage 2 curves and surfaces so far); the rest still in [docs/decisions.md](docs/decisions.md).

## V1

**Exposition standard (every stage).** Each model, fit, check and chart gets a written step-by-step explanation in its report page, in the style of `reports/how_it_works.html`:
- **Why:** the problem it solves, and what goes wrong without it.
- **How:** the mechanics in short concrete steps, with every symbol defined where it first appears and with numbers from this data set.
- **Where it comes from:** the theory, market convention or paper, cited.
- **How the pieces relate:** say when two quantities are views of the same thing (e.g. spot variance \(v_t\) and the forward variance curve \(\xi_t(\tau)\), with \(\xi_t(0) = v_t\)).
- **Page = code:** after writing, check every claim and number against the code and data, fix the page, and list the remaining differences. Anything described but not built in V1 goes on the V2 list below and is cited by its id (V2.n).

### Stage 1: Synthetic market and data layer (done)

- [x] Seeded 5-year market (29 Nov 2021 to 27 Nov 2026): 2-factor Bergomi equities with jumps, implied vol surfaces with real SPX smile shapes, policy-driven rates with Nelson-Siegel curves, FX, government bonds, dividends
- [x] Listed options and futures that age to expiry and settle at intrinsic
- [x] 14 mock vendors and 4 exchanges writing raw parquet, with injected quirks (missing days, fat fingers, late corrections, stale prints, holiday republication)
- [x] Canonical layer: contract universe (ids, SCD2 terms, xref), cleaned market tables, fix log
- [x] Market data monitor (`reports/market_data.html`)
- [x] Explainer with every model and chart formula (`reports/how_it_works.html`)
- [x] Contract universe docs (`docs/universe.md`)

### Stage 2: Risk dashboard

- [ ] Curve fitting: OIS discount and IBOR projection curves per currency, real conventions (A5), global Newton (C2), monotone convex (Hagan-West) interpolation (C3)
- [ ] Bonds: OIS plus one Z-spread per bond (C5)
- [ ] Surface fitting: SVI-JW per index and day, interpolated and extrapolated in T, butterfly, wing and calendar checks (logged; failing daily and scenario grids repaired by the smallest vega-weighted change in call prices)
- [ ] Pricers: bonds, IRS, BS vanillas, SLV barrier, Bergomi vol swap, variance swap, basket
- [ ] Full revaluation engine: P&L matrix [scenario × instrument]
- [ ] Volatility filtering and fitting: EWMA / GARCH per risk factor, standardised residuals
- [ ] FHS scenario generator: 1,000 filtered days plus a 25% blend of the 250-day stress window, every factor on the same days (R1), residuals rescaled to today's vol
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

## Run

```sh
uv sync
uv run python scripts/build_smile_library.py <dir>  # config/real_smiles (one-off; <dir>: raw end-of-day SPX option chains + parity forwards)
uv run python scripts/generate_market_data.py      # data/raw + data/_generator_truth (seeded)
uv run python scripts/build_canonical.py           # data/canonical + docs/universe.md
uv run python scripts/build_market_dashboard.py    # reports/market_data.html
uv run python scripts/build_writeup.py             # reports/how_it_works.html
uv run python scripts/build_curves_surfaces.py     # reports/curves_and_surfaces.html
workbench                     # dashboard at http://localhost:8765/: overview, decisions board, card ids
uv run pytest tests/test_<module>.py   # the tests for what you changed; the full suite before a PR
```

`data/` and `reports/` are generated and not tracked.

## Layout

```
config/       generator parameters
src/randr/
  marketdata/ simulation, mock vendors, ingester, raw-data checks
  canonical/  contract universe and cleaned market tables
  dashboard/  market data monitor
  curves/     bootstrap.py: OIS / IBOR bootstrap (still generator conventions, spline or log-linear)
  surfaces/   svi.py: SVI-JW fit and reading; essvi.py: comparison only; grid.py: scenario grid, check, repair
  scenarios/  fhs.py: EWMA, PCA, component rule, lookback constants
  risk/       measures.py: weighted VaR / ES
scripts/      entry points: read data, call src/randr, write pages (no model code)
experiments/  dated one-off studies that feed a decision card
tests/        one file per module; run the file you touched
```
