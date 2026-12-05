# Risk and Reconciliation

> **Multi-asset portfolio risk and daily P&L attribution on a 5-year seeded synthetic market (EUR, USD, SEK).**

An end-to-end quantitative finance pipeline built from scratch in Python—from noisy mock vendor feeds and contract-universe cleaning through curve/surface fitting, full-revaluation VaR/ES, and daily NAV reconciliation with Shapley factor attribution.

[Technical Specification](SPEC.md) · [Interactive System Map](docs/map.html) · [MIT License](LICENSE)

---

## Dashboards

### 1. Market Data Monitor (`reports/market_data.html`)
Tracks 5 years of daily feeds across 14 mock vendors and 4 exchanges, highlighting σ-moves, FX cross-checks, feed arrival timing, and canonical cleaning logs.

![Market Data Monitor](docs/images/market_data.png)

### 2. Full-Revaluation Risk (`reports/risk.html`)
Displays 1-day and 5-day VaR/ES (99% / 97.5%), Euler risk contributions across asset classes and positions, sensitivities, and Kupiec backtest diagnostics.

![Risk Dashboard](docs/images/risk.png)

### 3. NAV Reconciliation & P&L Explain (`reports/explain.html`)
Reconciles daily NAV across the 241-day window using Level 1 accounting decomposition, Level 2 active-group Shapley attribution, Carino multi-period linking, hygiene checks, and SLV/Bergomi model reserves.

![P&L Explain Dashboard](docs/images/explain.png)

---

## Architecture & Models

| Layer | What it builds |
|---|---|
| **1. Synthetic Market & Canonical Data** | Seeded 5-year world (29 Nov 2021 – 27 Nov 2026): 2-factor Bergomi equities with jumps, SPX-derived implied vol smiles, policy-driven Nelson-Siegel rates, FX, government bonds, dividends, and listed derivatives. Raw feeds include injected quirks (missing days, fat fingers, stale prints, late corrections, holiday republication) cleaned into canonical tables and a contract universe ([`docs/universe.md`](docs/universe.md)). |
| **2. Curves, Surfaces & Pricers** | OIS discount and IBOR projection curves via global Newton root-finding and monotone convex (Hagan-West) interpolation; bond Z-spreads over OIS; SVI-JW vol surfaces with butterfly, wing, and calendar arbitrage checks plus minimal vega-weighted call-price repair (and eSSVI fallback). In-house pricers for bonds, IRS, Black-Scholes vanillas, SLV barriers, Bergomi vol swaps, variance swaps, and multi-asset baskets. |
| **3. Full-Revaluation Risk** | EWMA / GARCH(1,1) volatility filtering, Filtered Historical Simulation (1,000 filtered days + 25% stress-window blend), full-revaluation P&L matrices, VaR/ES with Euler contributions, parallel & key-rate DV01, delta/gamma/vega/FX sensitivities, Taylor cross-checks, and Kupiec backtesting. |
| **4. NAV & P&L Explain** | Daily NAV history, Level 1 decomposition (`Price`, `FX`, `Carry`, `Other`), Level 2 active-group Shapley attribution (`Time`, `Spot`, `Rates`, `Vol`, `ZSpread`, `Div`, `FX`) with Taylor cross-checks, Carino linking across MTD and full window, hygiene flags, and SLV/Bergomi model reserves. |

---

## Generated Outputs

All HTML pages and write-ups are static, self-contained files built by `scripts/`:

| Page | Builder | Contents |
|---|---|---|
| `docs/map.html` | `scripts/build_map.py` | Product system map: outputs, derivations, KaTeX math, AST-extracted code, and checks |
| `reports/market_data.html` | `scripts/build_market_dashboard.py` | Market data monitor: 5-year synthetic feeds, vendor quirks, and canonical cleaning log |
| `reports/how_it_works.html` | `scripts/build_writeup.py` | Step-by-step explainer of the synthetic market generator and every chart formula |
| `reports/curves_and_surfaces.html` | `scripts/build_curves_surfaces.py` | OIS/IBOR curve fits, bond Z-spreads, SVI-JW vol surfaces, and arbitrage checks |
| `reports/risk.html` | `scripts/build_risk.py` | Full-revaluation VaR/ES, Euler contributions, sensitivities, and backtest diagnostics |
| `reports/risk_writeup.html` | `scripts/build_risk.py` | Method write-up for the book, pricers, FHS scenarios, and risk measures |
| `reports/explain.html` | `scripts/build_explain.py` | Daily NAV history, Level 1 & Level 2 Shapley P&L explain, Carino linking, hygiene checks, and model reserve |
| `reports/explain_writeup.html` | `scripts/build_explain.py` | Step-by-step write-up for native cash, Level 1/Level 2 explain, sticky-tenor roll-down, Carino linking, and diagnostics |

---

## Quickstart

```sh
uv sync

# 1. Optional: extract real SPX smile shapes from raw OptionsDX chains
uv run python scripts/build_smile_library.py <dir>

# 2. Generate synthetic market & canonical layer
uv run python scripts/generate_market_data.py      # data/raw + data/_generator_truth
uv run python scripts/build_canonical.py           # data/canonical + docs/universe.md
uv run python scripts/build_market_dashboard.py    # reports/market_data.html
uv run python scripts/build_writeup.py             # reports/how_it_works.html

# 3. Fit curves/surfaces & compute risk
uv run python scripts/build_curves_surfaces.py     # reports/curves_and_surfaces.html (4-8 min first run, then cached)
uv run python scripts/build_derived.py             # data/derived daily batch (incremental)
uv run python scripts/build_risk.py                # reports/risk.html + reports/risk_writeup.html
uv run python scripts/build_backtest.py            # backtest tables (--factors, --smoke)

# 4. Run NAV reconciliation & P&L explain
uv run python scripts/run_explain.py               # data/derived/explain_l1 + explain_l2 (~46 min on 12 cores)
uv run python scripts/build_explain.py             # reports/explain.html + reports/explain_writeup.html

# 5. Rebuild system map & run fast tests
uv run python scripts/build_map.py                 # docs/map.html
uv run pytest -m "not slow"                        # fast test suite (drop -m for slow/stored-data tests)
```

`data/` and `reports/` are generated locally and not tracked in git.

---

## Project Layout

```
config/       generator parameters, book definition, and model settings
docs/         system map (map.html, map/*.yaml), dashboard style guide, contract universe, screenshots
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
scripts/      pipeline entry points: read data, call src/randr, write pages
tools/        system map generator (mapgen)
experiments/  dated one-off research studies
tests/        unit and integration tests per module
```

---

## License

MIT — see [LICENSE](LICENSE).
