# The book, the pricers and the headline risk: research for B1, P1, P2, P3, R3, R4

2026-12-01. Long form behind six cards on the decisions board. The cards carry the options and the recommendation;
this note carries the reasoning and the numbers. Evidence scripts: `experiments/2026-12-01_bergomi_estimation.py`
(P3) and the timings and counts quoted inline (rerun commands at the end).

Facts used throughout:

- The NAV window runs 5 Dec 2025 to 27 Nov 2026 (253 business days).
- SX5E closes **today at its five-year low**, 1,923, down 55.7% from the start of the data and 15.5% since 1 Dec 2025.
  Every equity-down position in the book is at its most interesting today, and every barrier level is close to spot.
- About 1,250 weighted scenarios a day (1,000 filtered days at weight 0.075% each, 250 stress days at 0.1% each; R1).
- 12 cores, 15 GB on the machine that runs this.

---

## B1. The V1 book

### The question

Every pricer, scenario P&L and risk number needs positions. The terms also decide which models must exist and how
interesting the risk is on today's date.

### What the path says

The barrier is the position the path matters most for. A down-and-in put on SX5E, struck at inception:

| inception | SX5E at inception | lowest since / inception | 70% barrier | 75% barrier | 80% barrier |
|---|---|---|---|---|---|
| 3 Nov 2025 | 2,438 | 78.8% (today) | 12.6% away | 5.1% away | **hit today** |
| 1 Dec 2025 | 2,275 | 84.5% (today) | 20.7% away | 12.7% away | 5.6% away |
| 4 Dec 2025 | 2,353 | 81.7% (today) | 16.7% away | 8.9% away | 2.1% away |

So any inception before about September 2025 with a barrier at 66% or above has already knocked in, and the "barrier"
would be a vanilla put for the risk page. The inception date and the barrier level together decide whether the SLV
model is doing anything.

The rule already decided in SPEC §B1: calendar events (an option expiry, a coupon, IRS resets, ex-dividends) are put
inside the window on purpose; market events (knock-in, variance spikes) are not forced. Choosing the barrier level
after looking at the table above would force one, which is why the recommendation fixes the terms by a rule set on
the inception date.

### Recommended term sheet (option a)

Common inception **1 Dec 2025** for every OTC trade (the last Monday before the window), all strikes and levels set
from that day's market by rule. NAV target 100 MSEK.

| # | Position | Terms | Size |
|---|---|---|---|
| 1 | OMXS30 index position | spot | 15 MSEK |
| 2 | S&P 500 index position | spot, USD | 15 MSEK equivalent |
| 3 | SGB 0.75% 12 May 2028 | coupon 12 May 2026 in window | 25 MSEK nominal |
| 4 | DBR 1.7% 15 Aug 2032 | coupon 15 Aug 2026 in window | €1.5m nominal |
| 5 | SEK IRS, pay fixed vs STIBOR 3M | 5Y from 1 Dec 2025 at par; quarterly resets in window | 50 MSEK |
| 6a | Listed OESX put 19 Jun 2026, strike 2,300 | expires in window (expiry event, settles at intrinsic) | 50 contracts long |
| 6b | Listed OESX put 18 Jun 2027, strike 2,300 | alive today, real settles to test the BS pricer | 50 contracts long |
| 7 | Down-and-in put on SX5E | 2Y (1 Dec 2027), strike 100%, barrier 75% (1,706), daily close, no rebate | €2m notional long |
| 8 | Variance swap SX5E | 2Y, strike = fair at inception | €20k vega short |
| 9 | Volatility swap SX5E | 2Y, strike = fair at inception | €20k vega long |
| 10 | Composite basket call | equal weights SX5E / SPX / OMXS30 in SEK, 2Y, strike 100% | 10 MSEK notional long |
| – | Cash SEK / EUR / USD | accrues at the OIS overnight rate | balances NAV to 100 MSEK |

Scripted trades in the window: the 6a expiry, one unwind (half the OMXS30 position, 1 Jul 2026) and one new trade (the
IRS notional raised by 25 MSEK on 2 Mar 2026, at that day's par rate). These exercise the cash flow and entry/exit
paths of the reconciliation (SPEC §A2).

Why these choices:

- **2Y OTC maturity from 1 Dec 2025.** Remaining life today is one year, exactly the 1Y grid tenor; it stays inside
  the 2Y grid (S6), and the barrier, var and vol swap keep enough life for their models to matter.
- **Short variance, long volatility, same maturity and vega.** Their difference is the convexity adjustment, so the pair
  isolates exactly what Bergomi is in the book for (the vol-of-vol). The pair is small in money: see P3.
- **Composite basket** (each constituent converted to SEK at spot): FX passes through; a quanto needs FX vol and an
  equity-FX correlation the data does not have (there are no FX options).
- **Listed vanillas**: real exchange settles to test the BS pricer against, and the expiry is a real event.
- **75% barrier from the rule** sits 12.7% below spot today: close enough that SLV and closed-form BS disagree, not
  hand-placed at the spot.

### Alternatives

- **b. Tune the terms to today** (e.g. 80% barrier from 4 Dec 2025, 2.1% from spot). Maximum barrier gamma and model
  gap today, but chosen with knowledge of the path, which the "no forced market events" rule forbids in spirit.
- **c. Staggered inceptions** (each trade on its own past date, like a real book). More realistic NAV history; the
  table shows the barrier then knocks in or not depending on a date nobody chose for a reason.
- **d. Quanto basket.** Needs an assumed FX vol and equity-FX correlation (no FX option data). V2 material.
- **e. Fully static book.** Simpler reconciliation, but the cash flow and entry/exit columns of the explain stay empty.

---

## P1. Local vol from the grid

### The question

SLV needs Dupire local vol \(\sigma_{LV}(t, S)\). In total implied variance \(w(k, T)\) (Gatheral's form):

\[ \sigma_{LV}^2(k, T) = \frac{\partial_T w}{1 - \frac{k}{w}\partial_k w + \frac14\left(-\frac14 - \frac1w + \frac{k^2}{w^2}\right)(\partial_k w)^2 + \frac12 \partial_{kk} w} \]

The numerator is the calendar condition, the denominator Durrleman's \(g(k)\), the butterfly condition. The scenario
grid has 5 tenors × 25 nodes; between tenors \(w\) is linear in \(T\), so \(\partial_T w\) is a step function that jumps
at 1M, 3M, 6M, 1Y; between strike nodes nothing guarantees \(g > 0\). The static check and repair (M1) only enforce the
conditions *at the nodes*, on call prices.

### Routes

- **a. Refit SVI-JW on each scenario grid** (V2.7 into V1), Dupire on the slices. SVI-JW gives smooth \(k\)-derivatives
  per slice, but the slices are still joined in \(T\), so the \(\partial_T w\) jump remains unless the join is smoothed
  too; and a refit can reintroduce the arbitrage the repair removed (SVI-JW fails a check on a quarter of days, S4).
  Cost: about 0.16 s per surface fit → about 3 to 4 minutes a day for 1,250 grids.
- **b. Dupire in \(w\) on the repaired grid with smooth interpolation**: cubic spline in \(k\) per tenor,
  monotone cubic (PCHIP) in \(T\) at fixed \(k\), so \(\partial_T w\) is continuous and non-negative wherever the grid
  is calendar-free. Fast and simple. \(g(k)\) between nodes is not guaranteed positive, so a floor on local variance is
  needed, and the floor is a silent model change in exactly the wings a down-and-in put lives in.
- **c. Andreasen-Huge (2011)**: define the local vol directly as piecewise constant in \(T\) between the 5 tenors, and
  find it per interval by one implicit finite-difference step in strike,
  \((1 - \tfrac12 \Delta T\, \sigma^2(K) K^2 \partial_{KK})\, C(T_{j+1}) = C(T_j)\),
  fitted to the grid's 25 call prices. Positive and arbitrage-free by construction (the implicit step is a
  probability-preserving map), reprices the grid to the fit tolerance, and gives the interpolated call surface as a
  by-product. Five small least-squares fits per grid. The local vol is constant within each tenor interval, so it
  jumps in \(T\) at the tenors, but it is never negative or undefined, which is what breaks the SLV calibration.
- **d. Finite differences on call prices directly** (\(\partial_T C / \tfrac12 K^2 \partial_{KK} C\)). With 5 tenors the
  time derivative is as coarse as in b, and second differences of noisy prices amplify noise. Not recommended.

### The consistency point

Whatever is chosen must be used for **today's surface too**, not only for the scenarios. If today's local vol comes
from smooth SVI slices and the scenarios' from the grid, every scenario P&L contains the change of method, a fake P&L
that shows up in VaR. The grid is what the scenarios have, so the grid is also what today must use.

---

## P2. SLV calibration and its cost

### The model

\[ dS_t = (r - q) S_t\,dt + L(t, S_t)\sqrt{V_t}\, S_t\, dW^S_t, \qquad dV_t = \kappa(\bar v - V_t)dt + \eta\,\xi\sqrt{V_t}\, dW^V_t \]

with \(\eta \in [0, 1]\) the mixing fraction (0 is pure local vol). The leverage function makes the model reprice every
vanilla (Gyöngy):
\(L^2(t, S) = \sigma_{LV}^2(t, S) / \mathbb{E}[V_t \mid S_t = S]\). The conditional expectation is the hard part.

### Methods

- **Particle Monte Carlo** (Guyon and Henry-Labordère 2012): simulate N paths forward one day at a time and estimate
  \(\mathbb{E}[V \mid S]\) from the particles (binned or kernel) at each step.
  Timing of the core loop here (numpy, one core, stand-in local vol, 60 bins):

  | paths | daily steps | s per calibration | × 1,250, one core | × 1,250, 12 cores |
  |---|---|---|---|---|
  | 20,000 | 252 | 0.6 | 12 min | 1 min |
  | 50,000 | 126 | 0.8 | 17 min | 1.5 min |
  | 100,000 | 126 | 1.6 | 33 min | 3 min |
  | 100,000 | 252 | 3.1 | 65 min | 5.5 min |

  Add a pricing pass of the same size, the local vol lookup, and the barrier's remaining life (1Y today, 252 steps), and
  a daily run is about 2 hours on one core or about 10 to 15 minutes on 12. Daily risk can afford that. The backtest
  (R4) repeats it for every past day.
- **2D PDE**: solve the forward Kolmogorov equation for the joint density of \((S, V)\) (gives
  \(\mathbb{E}[V \mid S]\) exactly on the grid), then the backward pricing PDE with the barrier applied at each daily
  close. Craig-Sneyd ADI for the mixed derivative. No Monte Carlo noise, so scenario P&L is smooth in the inputs and
  greeks need no smoothing near the barrier. More code (two PDEs, stability with the correlation term); not timed here.
- **Proxy**: full SLV on about 100 scenarios spread over the PCA score space, a regression in spot and the leading scores
  for the other 1,150, the proxy error reported. A standard trick for heavy revaluations, but M1 says "recalibrated on
  each scenario grid", so this would change M1.

### Heston parameters and the mixing fraction

There are no barrier quotes, so the mixing fraction cannot be calibrated: whatever is chosen is a model assumption,
which is why the reserve column (SLV − BS) exists. Choices:

- **From the history (P3)**: the spot-vol correlation and the vol-of-vol of the fast Bergomi factor give \(\rho\) and \(\xi\),
  mean reversion from \(k_1\). One vol-of-vol story across the book.
- **Calibrated to today's vanillas**, then frozen. The usual desk route, but the leverage function makes the vanilla fit
  exact anyway, so the Heston fit mostly decides the forward smile, which vanillas do not pin.
- **By hand**, with \(\eta\) and the pure local-vol price (\(\eta = 0\)) both shown.

### Noise budget

With common random numbers across scenarios (D7.5) the scenario P&L noise is far smaller than the price standard error,
but it has not been measured. Proposed target: the standard error of the barrier's scenario P&L below 2% of its ES
contribution, measured on the first build; paths set from that, not guessed.

---

## P3. Bergomi parameters

### The model and what identifies what

Two-factor Bergomi, as the generator uses it:

\[ \xi_t(T) = \xi_0(T) \exp\!\big(\nu\alpha[(1-\theta)e^{-k_1(T-t)}X^1_t + \theta e^{-k_2(T-t)}X^2_t] - \tfrac12(\cdots)\big), \]

\(X^i\) unit OU processes with mean reversion \(k_i\) and correlation \(\rho_{12}\); \(\alpha\) normalises the mix.
At a constant tenor \(\tau\), the daily change of \(\ln \xi\) is a combination of the two factors weighted by
\(e^{-k_1 \tau}\) and \(e^{-k_2 \tau}\). So the **covariance of daily log changes of forward variance across tenors**
identifies all five: the decay of variance with tenor gives \(k_1, k_2\), the level gives \(\nu\), the shape of the
cross-tenor correlations gives \(\theta\) and \(\rho_{12}\). The spot-vol correlation comes from returns against the
short end. The smile does **not** identify the dynamics here: the generator's smile shapes are real SPX quotes, not
Bergomi output, so fitting \(\rho\) to the ATM skew recovers SPX's skew, not the simulated dynamics.

### Evidence: `experiments/2026-12-01_bergomi_estimation.py` (SX5E)

Fit of the five parameters to the off-diagonal covariance of daily \(\Delta \ln\) forward variance between the 9 vendor
tenors (the diagonal carries quote noise):

| input | days | \(\nu\) | \(k_1\) | \(k_2\) | \(\theta\) | \(\rho_{12}\) | \(\rho_{sv}\) |
|---|---|---|---|---|---|---|---|
| generator's noise-free ATM | 1,304 | 1.33 | 9.52 | 0.403 | 0.23 | 0.14 | −0.77 |
| generator's noise-free ATM | 1,000 | 1.26 | 9.53 | 0.403 | 0.24 | 0.12 | −0.76 |
| generator's noise-free ATM | 250 | 1.28 | 9.52 | 0.402 | 0.24 | 0.25 | −0.77 |
| vendor ATM quotes | 1,276 | 1.38 | 10.8 | 1.05 | 0.17 | 0.99 (bound) | −0.29 |
| vendor ATM quotes | 998 | 1.32 | 12.9 | 1.64 | 0.24 | 0.99 (bound) | −0.37 |
| vendor ATM quotes | 250 | 1.29 | 9.07 | 0.01 (bound) | 0.11 | 0.99 (bound) | −0.77 |
| **generator truth** | | **1.12** | **9.54** | **0.403** | **0.28** | **0.21** | **−0.72** |

With \(k_1, k_2, \theta, \rho_{12}\) fixed at the noise-free estimates, \(\nu\) alone from vendor quotes: 1.19 (1,000 days),
1.28 (250 days).

Reading:

1. On clean input the mean reversions come back almost exactly; \(\nu\) comes back 12 to 19% high. The likely cause is
   the generator's jump "vol kick" (each equity jump pushes the fast factor up), which a jump-free Bergomi can only
   explain with more vol-of-vol. That is a true feature of the market, not an estimation error.
2. On raw vendor quotes the 0.4% quote noise, differenced into forward variances between close tenors (1W, 1M, 2M),
   swamps the cross-tenor structure: \(k_2\) and \(\rho_{12}\) are not identified, and \(\rho_{sv}\) from the 1W bucket
   is attenuated to −0.3.
3. Fixing the shape and estimating only \(\nu\) is stable.

Not yet tested: the same fit on the fitted surface's ATM (SVI-JW, or the grid's ATM node) instead of raw quotes, which
should remove most of the noise; and \(\rho_{sv}\) from the 1M bucket instead of 1W.

### How much money rests on it

Second-order vol swap convexity \(\sqrt{K_{\text{var}}} - K_{\text{vol}} \approx \operatorname{Var}(I_T) / (8 K_{\text{var}}^{3/2})\),
flat \(\xi_0 = 23\%^2\), true shape:

| maturity | \(\nu = 0.8\) | \(\nu = 1.12\) (truth) | \(\nu = 1.33\) | \(\nu = 1.5\) |
|---|---|---|---|---|
| 6M | 0.06 | 0.13 | 0.18 | 0.23 |
| 1Y | 0.08 | 0.16 | 0.23 | 0.29 |
| 2Y | 0.10 | 0.21 | 0.30 | 0.38 |

(vol points). On a €20k-vega vol swap with one year left (B1), the 19% overestimate of \(\nu\) moves the price by about
0.07 vol points, €1.4k. In this synthetic market vol-of-vol is modest (\(\nu \approx 1.1\); real-market estimates are
often higher), so the Bergomi-vs-\(\sqrt{K_{\text{var}}}\) reserve will be small; the choice matters more for what it
teaches than for the NAV.

---

## R3. Headline risk numbers

### The arithmetic of the tail

With 1,250 weighted scenarios, the 1% tail holds 10 to 14 scenarios (10 if they are all stress days at 0.1%, 14 if all
filtered days at 0.075%); the 2.5% tail holds 25 to 34. ES at 99% is the weighted mean of about a dozen numbers; ES at
97.5% of about thirty.

### The options

- **99% VaR and 99% ES** (what SPEC §B8 and the curves page say today, with the residual add-on on ES99). Most
  conservative; tail estimate from about a dozen scenarios.
- **97.5% ES headline, 99% VaR beside it** (FRTB's pairing; docs/decisions.md recommends it). For a normal
  distribution 97.5% ES ≈ 99% VaR (2.34σ vs 2.33σ), so the headline is about as deep in the tail but averages three
  times as many scenarios; 99% VaR is kept because that is what the backtest tests.
- **95% VaR / ES**: stable, but too shallow for an options book whose risk is in the tail.

### Contributions

Euler contributions split the measure into additive pieces per instrument:
for ES, instrument \(i\)'s contribution is its weighted mean P&L across the tail scenarios, which sums exactly to the
ES. For VaR it is the instrument's P&L in the single quantile scenario (or a kernel around it), which jumps from day
to day as the quantile scenario changes. ES contributions are the stable choice whichever confidence level leads.

### Columns beside the headline

Plain HS (equal weights, no filter) beside FHS is already decided as the teaching comparison (decisions.md §1.7).
Delta-gamma-vega VaR beside full revaluation shows where the Taylor expansion fails (the barrier near the barrier).
Both are cheap once the P&L matrix exists.

---

## R4. Backtest scope

### What can be tested at all

- The book exists from 1 Dec 2025, so a book-level backtest covers the NAV window: 253 days, of which **232** (from
  6 Jan 2026) have a full 1,000-day lookback after the 60-day filter warm-up.
- Kupiec's test (likelihood ratio of the observed exception count against the binomial at \(1-\alpha\)), 5% level:

  | days | level | accept | power if the true rate is 2× | 3× |
  |---|---|---|---|---|
  | 232 / 250 | 99% | 1 to 6 exceptions | 0.24 | 0.63 |
  | 250 | 97.5% | 3 to 11 | 0.60 | 0.97 |
  | 1,000 | 99% | 5 to 16 | 0.78 | 1.00 |

  At 99% over one year, a model whose VaR is breached twice as often as it should be passes three times out of four.
  The book-level backtest is a demonstration, not a strong test. Testing 97.5% as well roughly doubles the power.
- The scenario generator itself (FHS per risk factor) can be backtested on every day with a full lookback in the
  history, factor by factor, at negligible cost: no pricing.

### Cost of doing it properly

One full daily run with per-scenario SLV is about 2 hours on one core (P2). The backtest needs one per day: 232 days ×
2 core-hours ≈ 460 core-hours ≈ 40 hours on 12 cores with Monte Carlo SLV at 100k paths; with 20k paths about a third
of that; with a PDE (no noise, likely sub-second) a few hours. The P2 choice sets the R4 cost.

### Options

- **a. Full engine on all 232 days**, run once in parallel and cached, rerun only when a model changes; plus the
  factor-level FHS backtest over the whole history.
- **b. Same days, cheaper barrier** (frozen leverage function, or the BS barrier in scenarios). Tests a different model
  than the page shows; the difference must then be reported as its own number.
- **c. A sample of days** (every 5th): 46 days at 99% expect 0.5 exceptions; the test has no power at all.
- **d. Factor-level backtest only**: powerful for the scenario generator, says nothing about the pricers.

---

## Rerun

```sh
uv run python experiments/2026-12-01_bergomi_estimation.py     # P3 table and convexity
```

The barrier table, Kupiec table, tail counts and particle timings were run inline on 2026-12-01 from
`data/canonical` (commands in the session; the particle loop used a stand-in local vol, so it times the loop, not a
calibrated model).

## After the challenge

Each card was given to an independent challenger; its points are on the cards. What changed:

- **B1** stays *a*, but the challenger is right that 1 Dec 2025 and 75% were picked after seeing the table. The record should
  state the rule (barrier at spot minus about 2.5 one-year standard deviations, rounded to 5%), and the build should show a day-1
  NAV and size table and the BS-vs-SLV barrier gap. At 50 contracts the OESX puts are about 1% of NAV, too small to matter.
- **P1** stays *c*, with a test that can reverse it: on the 1,250 repaired grids, how often *b*'s floor binds against how often
  *c*'s fit misses, and each one's repricing error under the daily SLV scheme.
- **P2** stays *a*. It now depends on P3. The switch threshold is about 8 s per scenario (15 minutes on 12 cores), not 3 s.
  The Bergomi-to-Heston mapping, an $\eta$ sweep and the Reiner-Rubinstein limit test go into the brief.
- **P3** stays *b*, with the shape now estimated **before the book starts**, to avoid look-ahead. Added option *e*: reviewed fixed
  values, with the estimator as a monitor. Two tests are still to run: the fit on the fitted surface's ATM, and a regeneration
  with no jumps.
- **R3** stays *b*, now with VaR backtested at 97.5% as well as 99%. The build must show ES97.5/ES99 on the actual book. Plain HS
  is a second scenario set for the barrier, so it is not free.
- **R4** changes from *a* to *e*: the full engine on the 232 book days, plus a cheap proxy on every day with a lookback, with the
  gap between them measured. The expected exception rate under R1's stress blend must be computed before Kupiec is read.
