# Open decisions for V1

> Moving to the decisions board: the Stage 2 curves and surfaces choices (D1.1, D1.2, D1.4 to D1.11, D2.1 to D2.3, §5, §6) are cards in `docs/decisions.yaml` (rendered on the dashboard's Decisions tab) and have been removed from here. The rest moves over stage by stage, and this file goes away when it is empty. Where this file and the board disagree, the board wins.

Each entry: what the question is, the options, and a recommendation. "Data" notes what the canonical layer already gives.
Decided items move into [SPEC.md](../SPEC.md). Stage numbers refer to the V1 checklist in the [README](../README.md).

Contents

1. [Shocking the market](#1-shocking-the-market): rate curves, forward curves, equity forwards, vol surfaces, FX, filtering
3. [Book](#3-book)
4. [Conventions](#4-conventions)
7. [Models and pricing](#7-models-and-pricing)
8. [Revaluation](#8-revaluation)
9. [Risk metrics](#9-risk-metrics)
10. [NAV and P&L explain](#10-nav-and-pl-explain)
11. [Dashboards and validation](#11-dashboards-and-validation)

---

## 1. Shocking the market

The scenario engine produces, for each historical day $h$ in the lookback (1,000 filtered days plus a 250-day stress window, decided R1), a shocked market $M_0 \oplus \Delta_h$ built on today's market $M_0$.
Four choices recur for every factor:

| Choice | Question |
|---|---|
| Coordinates | Which numbers get shocked: market quotes, fitted model parameters, or points on the built object |
| Shock type | Absolute ($x_0 + \Delta x$), relative ($x_0 e^{\Delta \ln x}$), or a transformed scale |
| Rebuild | Rebuild the curve / surface from shocked inputs, or shift the built object directly |
| Joint draws | All factors take the same historical day $h$, so cross-correlations (spot-vol, curve-basis, FX-equity) come for free |

Joint draws are not optional: they are the only thing holding correlation in historical simulation. Everything below assumes them.

### 1.1 Rate curves (discount / OIS)

Data: par OIS quotes 1W to 30Y for ESTR, SOFR, SWESTR; overnight fixings; policy rates and meeting dates in raw.

**D1.3 Front end and meeting dates**

The real OIS front end is a step function between central bank meetings. Options: (a) pillar-based like the rest of the curve, (b) a meeting-date step forward segment up to ~2Y, shocked as "number of cuts / hikes priced".
Note: the generator builds OIS quotes from a smooth Nelson-Siegel curve, not from the meeting steps, so (b) has nothing to fit in this data.
Recommendation: **(a) in V1**; (b) is V2.2, together with a generator change.

### 1.5 Vol surfaces

Data: vendor grid of 9 tenors (1W to 2Y) × 16 moneyness points (60% to 140%) per index, plus listed option settles.

**D1.12 Tenor and maturity**

- Shock in constant tenor (the grid is already constant tenor), then read at each trade's remaining maturity.
- Beyond 2Y (vol swap, variance swap if longer): flat forward variance extrapolation of $\theta$. Decide whether book maturities stay within 2Y instead.
- 1W slice: noisy; fitted with a lower weight, and its shock is capped or taken from the 1M slice.

**D1.13 Model parameters under a shocked surface**

Barrier and vol swap are decided (M1, M2 on the decisions board). Basket model for V1: correlated GBM with each asset's vol at one strike (2026-12-01; a richer basket model is V2.5). Open: the correlation estimator (D7.4).

| Instrument | Option A (exact, costly) | Option B (recommended) |
|---|---|---|
| Basket | Re-estimate correlation per scenario | Marginals from the shocked surfaces, correlation fixed (D7.4) |

### 1.6 FX

Data: EURSEK, USDSEK, EURUSD (ECB reference and a snapshot feed).
Shock: log returns. Shock **EURSEK and USDSEK** and derive EURUSD so the triangle holds exactly. No FX options in the book, so no FX vol.
To decide: which fixing is the NAV FX (ECB reference at 14:15 CET vs the end-of-day snapshot). This matters for the explain; the timing mismatch creates residual.

### 1.7 Filtering and FHS

$$z_{h,i} = \frac{\Delta x_{h,i}}{\hat\sigma_{h,i}}, \qquad \Delta x^{\text{scen}}_{h,i} = z_{h,i}\,\hat\sigma_{T,i}$$

**D1.14 Volatility filter**

| Option | For | Against |
|---|---|---|
| EWMA, $\lambda = 0.94$ (RiskMetrics) or $0.97$ | One parameter, robust, no estimation failures | Same decay for every factor |
| GARCH(1,1) per factor, MLE | Mean reversion, factor-specific | ~40 fits; some fail or hit boundaries (IGARCH) |
| GJR / EGARCH | Leverage asymmetry for equity | More parameters |

Recommendation: **EWMA in V1 for every factor, GARCH(1,1) fitted alongside as a diagnostic** (compare residual autocorrelation and the VaR backtest). The plan for GARCH as a full alternative is V2.3.

**D1.15 Further FHS choices**

- Warm-up: start the filter at the beginning of the data (2021); the lookback is decided (R1).
- Cross-sectional: same-day residual vectors keep the correlation of the standardised residuals. Per-factor rescaling can kink a curve when neighbouring pillars have different $\hat\sigma$. Check smoothness; the fallback is to filter PCA factors instead.
- Holidays: Swedish, US and TARGET calendars differ. Options: (a) union business-day grid, a missing day carries the move to the next open day; (b) zero change on closed days. Recommendation: **(a)**.
- Horizon: 1 day. 10 days by $\sqrt{10}$ scaling (simple, wrong under mean reversion) or overlapping 10-day changes (autocorrelated). Recommendation: **1 day only in V1**.
- Plain historical simulation (no filtering) always reported next to FHS. That comparison is the main thing the risk page teaches.

---

## 3. Book

All open items in SPEC §B1. These block both the risk and the NAV stages.

| Decision | Options | Recommendation |
|---|---|---|
| Size | NAV target, e.g. 100 MSEK | 100 MSEK |
| Positions | ~10: equities, bonds, IRS, vanillas, barrier, basket, var swap, vol swap, cash | Use listed options for vanillas (real settle prices to test against) |
| Static or traded | Static, or a few scripted trades in the window | A few: one new trade, one unwind, one expiry. Exercises cash flows and entries/exits |
| Inception | Before the window | Yes, so accrued, realised variance and barrier history exist on day 1 |
| Calendar events in window | Coupon, IRS reset and payment, option expiry, ex-dividend | Yes, chosen deliberately |
| Basket currency | Quanto into SEK, or composite | Composite: FX passes through, no quanto correlation needed |
| Cash interest | None, or accrue at OIS overnight | Accrue at OIS: gives a cash carry line |
| Barrier | Level, monitoring, rebate | Down-and-in put, daily close monitoring, no rebate, level ~70-80% |
| Vol / var swap maturity | Matching or not; within the 2Y surface | Matching, ≤ 2Y |

## 4. Conventions

Written in-house (no QuantLib). Scope to decide:

| Item | Proposal |
|---|---|
| Day counts | ACT/360, ACT/365F, 30/360, ACT/ACT ICMA (bonds) |
| Calendars | Existing `calendars.py` (TARGET, US, SE) plus joint calendars |
| Roll conventions | Following, modified following, end of month |
| Schedules | Backward from maturity, short front stub |
| Market conventions | OIS: ACT/360 annual both legs, T+2, payment lag. EURIBOR 6M swap: fixed 30/360 annual, float ACT/360 semi-annual. STIBOR 3M swap: fixed 30/360 annual, float ACT/360 quarterly |
| Tests | Hand-checked schedules and year fractions; the conventions are the most common silent error source |

## 7. Models and pricing

| Decision | Options | Recommendation |
|---|---|---|
| D7.1 Production vs benchmark per instrument | See SPEC §B7 | BS for vanillas, SLV for the barrier (BS closed form as the benchmark), Bergomi for the vol swap ($\sqrt{K_{var}}$ minus a convexity term as the benchmark), replication for the var swap |
| D7.2 SLV | Heston-type SV with a leverage function (particle method, Guyon & Henry-Labordère), or local vol only | SLV with fixed SV parameters and mixing fraction; local vol as the comparison |
| D7.3 Bergomi | 2-factor (matches the generator) or 1-factor | 2-factor, parameters from historical estimation (vol of vol from the $\theta$ history) |
| D7.4 Basket correlation | Historical (window, EWMA), shrinkage, PSD fix | 250-day EWMA of log returns, PSD fix by eigenvalue clipping; held fixed in scenarios |
| D7.5 Monte Carlo | Paths, seed, common random numbers across scenarios | Fixed seed and CRN across scenarios and bumps (otherwise noise swamps the P&L) |
| D7.6 Greeks | Analytic (BS), bump and reval, pathwise / likelihood ratio | Analytic where available, central bumps elsewhere; barrier: larger bumps near the barrier |
| D7.7 Var swap replication | Strike grid, wings, cap | Integrate the SVI-JW smile (S1) over a wide strike range, no cap; report the share of the strike from outside 60-140% |

## 8. Revaluation

| Decision | Options | Recommendation |
|---|---|---|
| Rebuild vs shift | Rebuild curves and surfaces per scenario, or shift built objects | Rebuild |
| Time | Instantaneous shocks, or a 1-day roll in each scenario | Instantaneous for VaR; carry handled in the explain |
| Output | P&L matrix [scenario × instrument], stored | Yes, plus base values and per-factor-group revals for the explain |
| Performance | ~10 positions × about 1,250 weighted scenarios (R1); the Monte Carlo instruments and the per-scenario SLV calibration (M1) dominate | Vectorise across scenarios; reduce paths only where the standard error report allows |

## 9. Risk metrics

Headline, weighting, Taylor column and contributions: decided R3. Backtest: decided R4.

| Decision | Options | Recommendation |
|---|---|---|
| Sensitivities | DV01 parallel + key rate, delta, gamma, vega buckets, FX delta, basket correlation, vanna / volga | All but vanna / volga |
| Stress scenarios | Historical windows outside the lookback, or none | The worst 10-day window in the 5-year history, as one stress |

## 10. NAV and P&L explain

| Decision | Options | Recommendation |
|---|---|---|
| D10.1 NAV history | Every day of the window, or T-1/T only | Every day (the explain needs it) |
| D10.2 Level 1 | CaseStudy split: price, FX, carry, settlement, other, cash flow | Same, with derivatives and cash added |
| D10.3 Carry definition | Sticky tenor (roll-down) or sticky date (forwards realised) | Sticky tenor; it matches how desks quote roll-down |
| D10.4 Level 2 method | Shapley over factor groups ($2^N$ revals), sequential waterfall, Taylor | Shapley, $N \le 6$ groups (rates, basis/spread, spot, dividends, vol, FX); Taylor as the cross-check |
| D10.5 FX split | Shapley including FX, or price at new FX (CaseStudy) | CaseStudy for FX, Shapley within the local price move |
| D10.6 Tolerance | bp of NAV | 0.5 bp of NAV per day, asserted in code |
| D10.7 Period | Daily, linked to MTD and window | Daily, linked geometrically (Carino or Menchero) |

## 11. Dashboards and validation

| Decision | Options | Recommendation |
|---|---|---|
| Pages | One page with tabs, or one page per stage | One page per stage, shared style module extracted from the market data monitor |
| Refresh | One script builds everything from a snapshot | Yes, `scripts/build_all.py` |
| Validation | Pricer tests vs closed forms, curve reprice < 0.01 bp, Monte Carlo standard error, analytic vs bump greeks, explain residual, generator truth recovery | All, in pytest; truth recovery tests run against `data/_generator_truth` |
| CI | GitHub Actions on a small generator config | Yes, once the generator has a small config |
