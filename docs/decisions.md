# Open decisions for V1

> Moving to the decisions board: the Stage 2 curves and surfaces choices (D1.1, D1.2, D1.4 to D1.11, D2.1 to D2.3, §5, §6) are now cards in `docs/decisions.yaml`, rendered by `scripts/build_decisions.py` into `reports/decisions.html`. The rest moves over stage by stage, and this file goes away when it is empty.

Each entry: what the question is, the options, and a recommendation. "Data" notes what the canonical layer already gives.
Decided items move into [SPEC.md](../SPEC.md). Stage numbers refer to the V1 checklist in the [README](../README.md).

Contents

1. [Shocking the market](#1-shocking-the-market): rate curves, forward curves, equity forwards, vol surfaces, FX, filtering
2. [Data access and storage](#2-data-access-and-storage)
3. [Book](#3-book)
4. [Conventions](#4-conventions)
5. [Curves](#5-curves)
6. [Surfaces](#6-surfaces)
7. [Models and pricing](#7-models-and-pricing)
8. [Revaluation](#8-revaluation)
9. [Risk metrics](#9-risk-metrics)
10. [NAV and P&L explain](#10-nav-and-pl-explain)
11. [Dashboards and validation](#11-dashboards-and-validation)

---

## 1. Shocking the market

The scenario engine produces, for each of 250 historical days $h$, a shocked market $M_0 \oplus \Delta_h$ built on today's market $M_0$.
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

**D1.1 Coordinates**

| Option | How | For | Against |
|---|---|---|---|
| A. Par quotes | $\Delta$ of each par swap rate, re-bootstrap | Same space the curve is built and hedged in; key-rate DV01 is the same bump; always reprices | Re-bootstrap per scenario (cheap: ~20 pillars) |
| B. Zero rates at pillars | $\Delta z(T_i)$, interpolate | No rebuild | Shock depends on the interpolation scheme; par risk needs a Jacobian |
| C. Factor model (Nelson-Siegel / PCA) | $\Delta$ level, slope, curvature | Smooth, few factors, good for FHS | Misses local moves; residual risk not captured; the generator is NS, so it would look too good here |

Recommendation: **A**. PCA of the par quote changes as a diagnostic only (and as the V2 route if per-pillar filtering kinks the curve, D1.6).

**D1.2 Shock type**

- Absolute bp is the standard and works at zero and negative rates.
- Relative or shifted-log suits regimes where rate vol scales with the level (2022 hikes on a near-zero base).
- With FHS the level effect is partly absorbed by the vol rescaling, which is the argument for absolute.

Recommendation: **absolute bp on par quotes**, rescaled by FHS.

**D1.3 Front end and meeting dates**

The real OIS front end is a step function between central bank meetings. Options: (a) pillar-based like the rest of the curve, (b) a meeting-date step forward segment up to ~2Y, shocked as "number of cuts / hikes priced".
Note: the generator builds OIS quotes from a smooth Nelson-Siegel curve, not from the meeting steps, so (b) has nothing to fit in this data.
Recommendation: **(a) in V1**; (b) to V2 together with a generator change.

### 1.2 Forward (projection) curves

Data: EURIBOR 6M and STIBOR 3M par swaps 1Y-30Y plus fixings. USD has SOFR only, so USD is single-curve.

**D1.4 How the projection curve moves relative to discounting**

| Option | How | Note |
|---|---|---|
| A. Shock IBOR par quotes, re-bootstrap with the shocked OIS curve | Basis moves as it did on day $h$ | Consistent with D1.1 A |
| B. Shock OIS, then the basis spread curve as its own factor | Same as A when both use day $h$ | Clearer attribution (rates vs basis), needed in the P&L explain anyway |
| C. Basis held fixed | Projection moves 1:1 with OIS | Loses basis risk; simplest |

Recommendation: **A for scenarios, report basis separately (B) in the sensitivities and the explain**. They agree by construction.

**D1.5 Interpolation (decides what the forward curve looks like)**

Shocking and bootstrapping are only as good as the interpolation: forwards are the derivative of the curve, so they amplify any kinks.

| Scheme | Forwards | Locality (a quote bump only moves nearby forwards) | Note |
|---|---|---|---|
| Log-linear discount factors | Piecewise flat, jumps at pillars | Fully local | Robust, simple; sawtooth forward curve |
| Linear in zero rates | Sawtooth, can jump | Local | Common, but ugly forwards |
| Cubic spline on zeros | Smooth | Non-local, can ring | Bump at 10Y moves the 2Y forward |
| Monotone convex (Hagan-West 2006) | Continuous, positive if inputs are | Nearly local | Standard choice when forwards matter |

Recommendation: **monotone convex**, with log-linear DF kept as a test reference (both must reprice the quotes exactly).

Also to decide here: what "unchanged curve" means for carry over one day. **Sticky tenor** (the curve is unchanged in tenor space, so the bond rolls down the curve) or **sticky date** (forwards are realised: today's 1Y-in-1Y becomes tomorrow's rate). This decides what the carry / roll-down line in the explain means (D10.3).

### 1.3 Government curves, bonds and spreads

Data: government par yields (UST, AAA EUR, SGB), bond clean prices.

**D1.6 Bond risk factor**

| Option | Bond price driven by | Shock |
|---|---|---|
| A. OIS + Z-spread per bond | OIS curve and a bond-specific spread | OIS as in 1.1; Z-spread $\Delta$ from the same bond's history |
| B. Fitted government curve + residual | Govt par yields (bootstrapped or NS) | $\Delta$ govt par yields per pillar, bond residual held fixed |
| C. Yield to maturity | One yield per bond | $\Delta$ yield; no curve consistency |

A gives the cleanest explain (rates vs credit) but a bond issued within the window has a short history. B uses quotes that always exist.
Recommendation: **A, with a fallback to the govt-curve spread change at the same maturity** for bonds with short history.

### 1.4 Equity forward and dividends

Data: index closes, implied dividend points per calendar year, index futures settles (quarterly), listed option settles.
Note: the vendor vol grid is quoted against spot moneyness $K/S$ and was built with a flat dividend yield $q$. The synthetic index also pays a continuous yield $q$ (no discrete ex-dividend drops), so on this data the discrete and yield forwards below agree; they would differ on real data. The forward used to fit the surface must be stated explicitly.

$$F(T) = S\,e^{\int_0^T r(u)\,du} - \sum_{t_i \le T} D_i\, e^{\int_{t_i}^T r(u)\,du} \quad\text{(discrete dividends)}, \qquad F(T)=S e^{(r-q)T}\ \text{(yield)}$$

**D1.7 Forward source**

| Option | For | Against |
|---|---|---|
| A. Discrete dividends from implied dividend points, with a seasonal profile within the year | Uses the data; correct shape around ex dates | Needs a profile assumption |
| B. Forward implied from futures and option put-call parity | Market-consistent at listed expiries | Only at listed expiries; noise |
| C. Flat yield $q$ | Matches how the vendor grid was built | Wrong for real data |

Recommendation: **A for pricing; B as a check against A** (it should agree to within noise). The surface fit uses the same forward as pricing.

**D1.8 Dividend shock**

- Sticky cash: dividends fixed in points, so the forward moves less than spot (right for announced, near dividends).
- Proportional: dividends scale with spot, so the forward moves 1:1 with spot.
- Own factor: the historical relative change of the implied dividend points per year (in the data), drawn jointly with spot.

Recommendation: **own factor** (it also gives dividend risk as a line in the explain). Repo / borrow: none in the data, set to 0.

### 1.5 Vol surfaces

Data: vendor grid of 9 tenors (1W to 2Y) × 16 moneyness points (60% to 140%) per index, plus listed option settles.

**D1.9 Coordinates**

| Option | Factors | Arbitrage after shock | Note |
|---|---|---|---|
| A. Grid points | 144 relative vol changes | Not guaranteed | Grid noise becomes risk; needs refitting anyway to price off-grid |
| B. eSSVI parameters | $\theta(T_j)$ per tenor, $\rho$ parameters, $\eta$, $\gamma$ | Guaranteed if the shocked parameters stay inside the no-arbitrage domain | ~13 factors per index; natural vega buckets |
| C. PCA of grid changes | Level, term, skew (3-4 factors) | Not guaranteed | Smooth, few factors; drops index-specific moves |
| D. ATM vol per tenor, skew held | 9 factors | Depends on the skew rule | Simple; misses skew risk, which matters for the barrier |

Recommendation: **B**. Changes in the fitted parameters from day $h-1$ to $h$ are the shocks.

**D1.10 Shock type per parameter (keeps the shocked surface valid)**

| Parameter | Transform | Why |
|---|---|---|
| $\theta(T)$ | relative, $\theta_0 e^{\Delta \ln\theta}$ | Positive; vol of vol scales with level |
| $\rho$ | absolute in $\operatorname{atanh}\rho$ | Stays in $(-1, 1)$ |
| $\eta$ | relative | Positive |
| $\gamma$ | held fixed or absolute | Usually stable; fitting noise otherwise |

After shocking, check calendar ($\theta$ non-decreasing in $T$, plus the eSSVI calendar condition) and butterfly ($\theta\varphi(1+|\rho|) \le 4$). Repair options: clip into the domain (simple), or shock in the Mingone reparametrisation, where the domain is a product of intervals, so any shock stays valid (cleanest). Recommendation: **shock in the reparametrised space**, which also makes the fit and the shock share one parameter vector.

**D1.11 Smile dynamics: which coordinate is held fixed**

| Rule | Held fixed when spot moves | Effect on delta |
|---|---|---|
| Sticky strike | $\sigma(K)$ | BS delta |
| Sticky moneyness | $\sigma(K/F)$ | Delta includes a skew term; vol rises when spot falls (correct sign for equity) |
| Sticky delta | $\sigma(\Delta)$ | FX convention |

Equity index data sits between sticky strike and sticky moneyness. The skew stickiness ratio is around 1.5 (Bergomi, *Stochastic Volatility Modeling*).
In historical simulation the rule is implicit: shocking eSSVI parameters in $k = \ln K/F$ is sticky moneyness, and the spot-vol correlation comes from the joint draw.
Recommendation: **sticky moneyness in scenarios**. Report both sticky strike and sticky moneyness deltas on the risk page.

**D1.12 Tenor and maturity**

- Shock in constant tenor (the grid is already constant tenor), then read at each trade's remaining maturity.
- Beyond 2Y (vol swap, variance swap if longer): flat forward variance extrapolation of $\theta$. Decide whether book maturities stay within 2Y instead.
- 1W slice: noisy; fitted with a lower weight, and its shock is capped or taken from the 1M slice.

**D1.13 Model parameters under a shocked surface**

| Instrument | Option A (exact, costly) | Option B (recommended) |
|---|---|---|
| Barrier (SLV) | Recalibrate the leverage function per scenario | Leverage function from the shocked eSSVI local vol (closed form), stochastic vol parameters fixed |
| Vol swap (Bergomi) | Recalibrate $\nu$, correlations per scenario | Forward variance $\xi_0(T)=\partial_T\theta$ from the shocked surface, $\nu$ and correlations fixed |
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

Recommendation: **EWMA in V1 for every factor, GARCH(1,1) fitted alongside as a diagnostic** (compare residual autocorrelation and the VaR backtest). The plan for GARCH as a full alternative goes to V2.

**D1.15 Further FHS choices**

- Warm-up: start the filter at the beginning of the data (2021), use only the last 250 residuals.
- Cross-sectional: same-day residual vectors keep the correlation of the standardised residuals. Per-factor rescaling can kink a curve when neighbouring pillars have different $\hat\sigma$. Check smoothness; the fallback is to filter PCA factors instead.
- Holidays: Swedish, US and TARGET calendars differ. Options: (a) union business-day grid, a missing day carries the move to the next open day; (b) zero change on closed days. Recommendation: **(a)**.
- Horizon: 1 day. 10 days by $\sqrt{10}$ scaling (simple, wrong under mean reversion) or overlapping 10-day changes (autocorrelated). Recommendation: **1 day only in V1**.
- Plain historical simulation (no filtering) always reported next to FHS. That comparison is the main thing the risk page teaches.

---

## 2. Data access and storage

**D2.1 Market snapshot on a date.** One loader returns everything for date $t$. The question is which version of the data:
(a) the final, corrected data (simplest), or (b) as known at $t$, ignoring corrections published later (point-in-time, needed for honest backtests and for the explain to reconcile against what was reported that day).
Raw keeps both publication and value dates, so (b) is possible. Recommendation: **(b) available, (a) the default for risk**.

**D2.2 Derived outputs.** Fitted curves, surface parameters, residuals, the P&L matrix and sensitivities go under `data/derived/`. Per day or one file per object? Recommendation: one parquet table per object with a date column, like canonical.

**D2.3 Conventions vs the generator.** The generator prices swap quotes with year fractions only (annual fixed leg, no day counts, calendars or spot lag) and a smooth Nelson-Siegel OIS curve.
Options: (a) the bootstrap uses the same simplified conventions, so curves reproduce the truth exactly; (b) real conventions in pricing and the generator updated to match; (c) real conventions in pricing, accepting a small mismatch to truth (the bootstrap still reprices quotes exactly).
Recommendation: **(b)**. The conventions module is needed anyway, and a generator change now is cheap compared to living with two conventions.

## 3. Book

All open items in SPEC B1. These block both the risk and the NAV stages.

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

## 5. Curves

| Decision | Options | Recommendation |
|---|---|---|
| Curve set | OIS per ccy + EURIBOR 6M + STIBOR 3M; USD single-curve | As listed |
| Collateral / discounting | OIS in each currency's own curve; cross-currency basis ignored | Own-currency OIS, no xccy basis in V1 |
| Bootstrap | Sequential, or global solve (Newton on all pillars) | Global Newton: it gives the Jacobian for par-quote DV01 directly |
| Interpolation | See D1.5 | Monotone convex |
| Turn of year | Ignored or a jump | Ignored (generator has none) |
| Bond curve | See D1.6 | OIS + Z-spread |

## 6. Surfaces

| Decision | Options | Recommendation |
|---|---|---|
| Model | eSSVI (decided) | eSSVI |
| $\rho(\theta)$ form | Linear in $\theta$, $\tanh$, piecewise per slice | Per slice, interpolated (Corbetta et al.); the global (Mingone) method if the per-slice fit is unstable |
| $\varphi(\theta)$ | Power law $\eta\theta^{-\gamma}(1+\theta)^{\gamma-1}$, Heston-like | Power law (what the generator uses) |
| Inputs | Vendor grid, listed option settles, or both | Vendor grid to fit; listed settles as an out-of-sample check |
| Weights | Equal in vol, vega, bid-ask | Vega weights, 1W slice down-weighted |
| Arbitrage check | Built in by the domain, plus a dense-grid check of $g(k) \ge 0$ and calendar | Both; log any violation |
| Quality output | Residual per quote | Feeds the monitor and flags bad quotes |
| Later (V2) | See the README | |

## 7. Models and pricing

| Decision | Options | Recommendation |
|---|---|---|
| D7.1 Production vs benchmark per instrument | See SPEC B7 | BS for vanillas, SLV for the barrier (BS closed form as the benchmark), Bergomi for the vol swap ($\sqrt{K_{var}}$ minus a convexity term as the benchmark), replication for the var swap |
| D7.2 SLV | Heston-type SV with a leverage function (particle method, Guyon & Henry-Labordère), or local vol only | SLV with fixed SV parameters and mixing fraction; local vol as the comparison |
| D7.3 Bergomi | 2-factor (matches the generator) or 1-factor | 2-factor, parameters from historical estimation (vol of vol from the $\theta$ history) |
| D7.4 Basket correlation | Historical (window, EWMA), shrinkage, PSD fix | 250-day EWMA of log returns, PSD fix by eigenvalue clipping; held fixed in scenarios |
| D7.5 Monte Carlo | Paths, seed, common random numbers across scenarios | Fixed seed and CRN across scenarios and bumps (otherwise noise swamps the P&L) |
| D7.6 Greeks | Analytic (BS), bump and reval, pathwise / likelihood ratio | Analytic where available, central bumps elsewhere; barrier: larger bumps near the barrier |
| D7.7 Var swap replication | Strike grid, wings, cap | Integrate the eSSVI smile over a wide strike range, no cap; report the share of the strike from outside 60-140% |

## 8. Revaluation

| Decision | Options | Recommendation |
|---|---|---|
| Rebuild vs shift | Rebuild curves and surfaces per scenario, or shift built objects | Rebuild (follows from D1.1, D1.9) |
| Time | Instantaneous shocks, or a 1-day roll in each scenario | Instantaneous for VaR; carry handled in the explain |
| Output | P&L matrix [scenario × instrument], stored | Yes, plus base values and per-factor-group revals for the explain |
| Performance | ~10 positions × 250 scenarios; the Monte Carlo instruments dominate | Vectorise across scenarios; reduce paths only where the standard error report allows |

## 9. Risk metrics

| Decision | Options | Recommendation |
|---|---|---|
| Confidence / horizon | 95, 97.5, 99%; 1 day | 97.5% ES and 99% VaR headline, 1 day |
| Weighting | Equal, age-weighted (BRW), FHS | FHS and plain HS side by side |
| Full reval vs Taylor | Delta-gamma-vega VaR next to full reval | Yes, as a comparison column |
| Contributions | Euler (component), marginal, incremental | Euler from the scenario P&L (VaR from the scenarios nearest the quantile, ES from the tail mean) |
| Sensitivities | DV01 parallel + key rate, delta, gamma, vega buckets, FX delta, basket correlation, vanna / volga | All but vanna / volga |
| Stress scenarios | Historical windows outside the 250 days, or none | The worst 10-day window in the 5-year history, as one stress |
| Backtest | Kupiec, Christoffersen | Kupiec on 1-day 99% VaR over the history that has a full window before it |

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
