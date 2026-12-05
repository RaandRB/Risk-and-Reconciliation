# Risk and Reconciliation

A multi-asset portfolio (EUR, USD, SEK) built on a 5-year seeded synthetic market, implementing an end-to-end pipeline from raw vendor feeds through curve/surface fitting, full-revaluation risk, and daily NAV reconciliation with Shapley P&L explain.

Technical specification: [SPEC.md](SPEC.md) · System map: [`docs/map.html`](docs/map.html)

## What It Implements

- **Synthetic market & canonical data layer:** Seeded 5-year market (29 Nov 2021 – 27 Nov 2026) featuring 2-factor Bergomi equities with jumps, implied volatility surfaces with SPX smile shapes, policy-driven rates with Nelson-Siegel curves, FX, government bonds, dividends, and listed options/futures. Fourteen mock vendors and four exchanges write raw parquet feeds with injected quirks (missing days, fat fingers, late corrections, stale prints, holiday republication), which are cleaned into canonical tables, a contract universe (`docs/universe.md`), and a fix log.
- **Curves, volatility surfaces & pricers:** OIS discount and IBOR projection curves per currency using global Newton root-finding and monotone convex (Hagan-West) interpolation; bond Z-spreads over OIS; SVI-JW volatility surfaces with butterfly, wing, and calendar arbitrage checks and vega-weighted call-price repair; and pricers for bonds, interest rate swaps, Black-Scholes vanillas, SLV barrier options, Bergomi volatility swaps, variance swaps, and multi-asset baskets.
- **Full-revaluation risk:** EWMA/GARCH volatility filtering, Filtered Historical Simulation (1,000 filtered days with a 25% stress-window blend), full-revaluation P&L matrices, VaR and Expected Shortfall with Euler contributions by instrument, type, and currency, factor sensitivities (parallel and key-rate DV01, delta, gamma, vega buckets, FX delta), and Kupiec backtesting.
- **NAV reconciliation & P&L explain:** Daily NAV history, Level 1 accounting decomposition (price, FX, carry, coupons/settlement, cash flow), Level 2 active-group Shapley factor attribution (`Time`, `Spot`, `Rates`, `Vol`, `ZSpread`, `Div`, `FX`) with a greek-based Taylor cross-check, Carino multi-period linking, daily hygiene checks, and SLV/Bergomi model reserves.

## Outputs

Generated HTML pages (rebuild commands under [Run](#run)):

| Page | Built by | What it shows |
|---|---|---|
| `docs/map.html` | `scripts/build_map.py` | Product system map: outputs, derivations, KaTeX math, AST-extracted code, and checks |
| `reports/market_data.html` | `scripts/build_market_dashboard.py` | Market data monitor: 5-year synthetic feeds, vendor quirks, and canonical cleaning log |
| `reports/how_it_works.html` | `scripts/build_writeup.py` | Step-by-step explainer of the synthetic market generator and every chart formula |
| `reports/curves_and_surfaces.html` | `scripts/build_curves_surfaces.py` | OIS/IBOR curve fits, bond Z-spreads, SVI-JW vol surfaces, and arbitrage checks |
| `reports/risk.html` | `scripts/build_risk.py` | Full-revaluation VaR/ES, Euler contributions, sensitivities, and backtest diagnostics |
| `reports/risk_writeup.html` | `scripts/build_risk.py` | Method write-up for the book, pricers, FHS scenarios, and risk measures |
| `reports/explain.html` | `scripts/build_explain.py` | Daily NAV history, Level 1 & Level 2 Shapley P&L explain, Carino linking, hygiene checks, and model reserve |
| `reports/explain_writeup.html` | `scripts/build_explain.py` | Step-by-step write-up for native cash, Level 1/Level 2 explain, sticky-tenor roll-down, Carino linking, and diagnostics |

## Run

```sh
uv sync
uv run python scripts/build_smile_library.py <dir>  # optional: config/real_smiles from raw OptionsDX SPX chains
uv run python scripts/generate_market_data.py      # data/raw + data/_generator_truth (seeded)
uv run python scripts/build_canonical.py           # data/canonical + docs/universe.md
uv run python scripts/build_market_dashboard.py    # reports/market_data.html
uv run python scripts/build_writeup.py             # reports/how_it_works.html
uv run python scripts/build_curves_surfaces.py     # reports/curves_and_surfaces.html (4-8 min first run, then cached)
uv run python scripts/build_derived.py             # data/derived daily batch (incremental)
uv run python scripts/build_risk.py                # reports/risk.html + reports/risk_writeup.html
uv run python scripts/build_backtest.py            # backtest tables (--factors, --smoke)
uv run python scripts/run_explain.py               # data/derived/explain_l1 + explain_l2 (~46 min on 12 cores)
uv run python scripts/build_explain.py             # reports/explain.html + reports/explain_writeup.html
uv run python scripts/build_map.py                 # docs/map.html
uv run pytest -m "not slow"                        # fast test suite (drop -m for slow/stored-data tests)
```

`data/` and `reports/` are generated and not tracked.

## Project Layout

```
config/       generator parameters, book definition, and model settings
docs/         system map (map.html, map/*.yaml), dashboard style guide, contract universe
src/randr/
  marketdata/ simulation, mock vendors, ingester, raw-data checks
  canonical/  contract universe and cleaned market tables
  conventions/ day counts, calendars, schedules, instrument conventions
  forwards/   equity forward from dividend points, FX forward
  curves/     Newton fit (OIS, IBOR), monotone convex, bonds and Z-spread
  surfaces/   SVI-JW fit and Surface, Dupire local vol, eSSVI fallback, grid check/repair
  market/     Snapshot, Market, build_market, daily batch
  book/       positions, scripted trades, path state
  pricing/    one module per instrument family, SLV, Bergomi, dispatch
  scenarios/  factors, FHS filter and blocks, vol PCA, shock
  risk/       reval, measures, contrib, addon, sensitivities, taylor, backtest
  explain/    Level 1 accounting, Carino linking, Level 2 Shapley, diagnostics
  dashboard/  market data monitor, shared page style (style.py, css/)
scripts/      entry points: read data, call src/randr, write pages
tools/        system map generator (mapgen)
experiments/  dated one-off research studies
tests/        unit and integration tests per module
```

## License

MIT — see [LICENSE](LICENSE).
