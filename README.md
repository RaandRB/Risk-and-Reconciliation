# Risk and Reconciliation

A multi-asset book (EUR, USD, SEK) on a fully synthetic market: full revaluation, risk, and NAV reconciliation.
Design: [SPEC.md](SPEC.md). Decision board & build process: `workbench/` (dashboard: `workbench`; legacy Stage 3 notes in [workbench/decisions-legacy.md](workbench/decisions-legacy.md)).

## Outputs

What the project actually builds (generated HTML pages; rebuild commands under `## Run`):

| Page | Built by | What it shows |
|---|---|---|
| `docs/map.html` | `scripts/build_map.py` | Product-only system map: outputs, derivations, KaTeX math, AST-extracted code and checks |
| `reports/market_data.html` | `scripts/build_market_dashboard.py` | Market data monitor: 5-year synthetic feeds, vendor quirks and canonical cleaning log |
| `reports/how_it_works.html` | `scripts/build_writeup.py` | Step-by-step explainer of the synthetic market generator and every chart formula |
| `reports/curves_and_surfaces.html` | `scripts/build_curves_surfaces.py` | OIS/IBOR curve fits, bond Z-spreads, SVI-JW vol surfaces and arbitrage checks |
| `reports/risk.html` | `scripts/build_risk.py` | Full-revaluation VaR/ES, Euler contributions, sensitivities and backtest diagnostics |
| `reports/risk_writeup.html` | `scripts/build_risk.py` | Method write-up for the book, pricers, FHS scenarios and risk measures |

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

### Stage 2: Risk dashboard (done)

- [x] Curve fitting: OIS discount and IBOR projection curves per currency, real conventions (A5), global Newton (C2), monotone convex (Hagan-West) interpolation (C3)
- [x] Bonds: OIS plus one Z-spread per bond (C5)
- [x] Surface fitting: SVI-JW per index and day, interpolated and extrapolated in T, butterfly, wing and calendar checks (logged; failing daily and scenario grids repaired by the smallest vega-weighted change in call prices)
- [x] Pricers: bonds, IRS, BS vanillas, SLV barrier, Bergomi vol swap, variance swap, basket
- [x] Full revaluation engine: P&L matrix [scenario × instrument]
- [x] Volatility filtering and fitting: EWMA / GARCH per risk factor, standardised residuals
- [x] FHS scenario generator: 1,000 filtered days plus a 25% blend of the 250-day stress window, every factor on the same days (R1), residuals rescaled to today's vol
- [x] Sensitivities: DV01 (parallel, key rate), delta, gamma, vega buckets, FX delta
- [x] VaR / ES, Euler contributions by instrument, type and currency
- [x] Backtesting (Kupiec): code, tests and the per-factor backtest; the full run is V2.16, the exceedance plot V2.17
- [x] Dashboard page (`reports/risk.html`, method in `reports/risk_writeup.html`)
- [x] Step-by-step exposition for every part (`reports/curves_and_surfaces.html`, `reports/risk_writeup.html`), checked against the code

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
- [ ] V2.14 Plain historical simulation by full revaluation of the whole book (R3's side column is a Taylor approximation of it: it overstates FHS ES97.5 by 15%, so it is a rough bound); `run_risk.py --plain-hs` revalues the barrier alone. About an hour per horizon on 12 workers, stored beside `pnl`
- [ ] V2.15 Fallback for a failed refit: check whether Fengler's (2009) arbitrage-free smoothing spline on call prices should replace the eSSVI fallback (decided P5), against eSSVI on the fallback count, the refit error of the fallback slices and the local vol they give, on the repaired scenario grids
- [ ] V2.16 Full backtest run: the full engine on the 232 NAV-window days (measured in part 8: about 19 min a window day and 23 min a proxy day on 12 cores, so about 10.6 days for all 703 days; resumable per day) and the proxy minus full engine on the overlap (decided R4). V1 ships the backtest code and tests, the per-factor FHS backtest and the measured per-day cost
- [ ] V2.17 Backtest exceedance plot on the risk page: the book's daily exceptions against VaR over time (the series exists only for the 15-day smoke run until V2.16 runs the full backtest).

## Run

```sh
uv sync
uv run python scripts/build_smile_library.py <dir>  # config/real_smiles (one-off, not in the repo; <dir>: raw end-of-day SPX option chains + parity forwards, free download from optionsdx.com)
uv run python scripts/generate_market_data.py      # data/raw + data/_generator_truth (seeded)
uv run python scripts/build_canonical.py           # data/canonical + docs/universe.md
uv run python scripts/build_market_dashboard.py    # reports/market_data.html
uv run python scripts/build_writeup.py             # reports/how_it_works.html
uv run python scripts/build_curves_surfaces.py     # reports/curves_and_surfaces.html (4 to 8 min the first time, then cached)
uv run python scripts/build_derived.py             # data/derived daily batch (incremental)
uv run python scripts/build_risk.py                # reports/risk.html + risk_writeup.html (flags run the revaluation tables)
uv run python scripts/build_backtest.py            # backtest tables (--factors, --smoke; the full run is V2.16)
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
  conventions/ day counts, calendars, schedules, instrument conventions
  forwards/   equity forward from dividend points, FX forward
  curves/     Newton fit (OIS, IBOR), monotone convex, bonds and Z-spread
  surfaces/   svi.py, surface.py: SVI-JW fit and Surface; localvol.py: Dupire; essvi.py: fallback; grid.py: grid, check, repair
  market/     Snapshot, load_snapshot, Market, build_market, daily batch
  book/       positions, scripted trades, path state
  pricing/    one module per instrument family, SLV, Bergomi, dispatch
  scenarios/  factors, FHS filter and blocks, vol PCA, shock
  risk/       reval, measures, contrib, addon, sensitivities, taylor, backtest
  dashboard/  market data monitor, shared page style (style.py, css/)
scripts/      entry points: read data, call src/randr, write pages (no model code)
experiments/  dated one-off studies that feed a decision card
tests/        one file per module; run the file you touched
```
