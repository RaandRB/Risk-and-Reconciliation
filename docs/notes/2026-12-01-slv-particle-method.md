# SLV particle method, step by step

This is the walkthrough asked for on P2, which was decided as option a: particle Monte Carlo, with the Heston part
taken from history. It covers what the method calibrates, why the problem looks circular and how the particles get
around that, the algorithm as we will run it on each scenario grid, how to check it, and where it goes wrong.

## 1. The question

The barrier is priced with stochastic local volatility:

\[ \frac{dS_t}{S_t} = (r - q)\,dt + L(t, S_t)\sqrt{V_t}\, dW^S_t, \qquad dV_t = \kappa(\bar v - V_t)\,dt + \eta\,\xi\sqrt{V_t}\, dW^V_t, \qquad d\langle W^S, W^V\rangle_t = \rho\,dt. \]

The Heston part (\(V\)) gives the dynamics: vol moves on its own, correlated with spot. The leverage function \(L(t,S)\)
then corrects the model so that it reprices every vanilla on the grid. That is the requirement. A barrier price is only
believable if the same model gets the vanillas right, because the vanillas are what the hedge is made of.

So the question is which \(L\) makes the model's vanilla prices equal to the market's.

## 2. The key idea: match the local variance in expectation

Gyöngy's theorem says that two models have the same one-dimensional marginals, and so the same vanilla prices at every
strike and maturity, if their expected instantaneous variance, conditional on spot, is the same. Dupire's local vol
\(\sigma_{LV}(t,S)\) (from P1: SVI-JW refitted on the grid, Dupire on the slices) is the one-factor model that reprices
the vanillas. SLV therefore reprices them when

\[ L^2(t, S)\;\mathbb{E}\!\left[V_t \mid S_t = S\right] = \sigma_{LV}^2(t, S) \quad\Longrightarrow\quad L(t,S) = \frac{\sigma_{LV}(t,S)}{\sqrt{\mathbb{E}[V_t \mid S_t = S]}}. \]

In words: wherever spot happens to be at time \(t\), the stochastic variance is on average too high or too low by some
factor, and \(L^2\) divides that factor out.

The difficulty is that \(\mathbb{E}[V_t \mid S_t = S]\) is a property of the model's own joint distribution of \((S_t, V_t)\),
and that distribution depends on \(L\) at all earlier times. The equation for \(L\) contains the law of the process it
drives (a McKean nonlinear SDE). There is no closed form, and a naive fixed point (guess \(L\), simulate, update \(L\),
simulate again) costs a full simulation per iteration.

## 3. Why it is not really circular

The dependence only runs forward in time. To set \(L\) at time \(t_k\) you need the joint law of \((S, V)\) at \(t_k\),
and that law depends only on \(L\) at times before \(t_k\). If you simulate many paths forward one day at a time, then
at every step you already hold a large sample of \((S_{t_k}, V_{t_k})\) drawn from the right law. You estimate the
conditional expectation from that sample, set \(L(t_k,\cdot)\), and take the next step.

This is Guyon and Henry-Labordère's particle method (2012). The paths are "particles" because they interact: each one's
next step uses \(L\), and \(L\) is estimated from all of them. One forward pass calibrates the whole leverage surface.
No iteration is needed.

## 4. The conditional expectation from a cloud of particles

At step \(k\) we have \(N\) particles \((S^i, V^i)\). We need \(\mathbb{E}[V \mid S = s]\) as a function of \(s\). There are
two standard estimators.

**Kernel (Nadaraya-Watson):**

\[ \widehat{\mathbb{E}}[V \mid S = s] = \frac{\sum_i V^i\, K_h(S^i - s)}{\sum_i K_h(S^i - s)}, \]

with \(K_h\) a smooth bump (Gaussian or quartic) of width \(h\). Guyon and Henry-Labordère take
\(h \approx \kappa_h\, \sigma\, S_0 \sqrt{\max(t, t_{\min})}\, N^{-1/5}\), which scales with the spread of the cloud and
shrinks slowly as \(N\) grows. They evaluate it on a grid of a few hundred \(s\) values and interpolate.

**Binned (what the P2 timing used):** sort the particles by \(\ln S\) and split them into \(M\) bins with equal counts
(60 in the timing). Take the mean of \(V\) in each bin, put that value at the bin's mean \(\ln S\), and interpolate
linearly between bins. With equal counts the noise is the same in every bin, wings included. It costs one sort per
step, \(O(N \log N)\), which is cheap in numpy.

Both estimators trade bias against noise. Wide bins or a large \(h\) average over spots where \(\mathbb{E}[V\mid S]\)
really differs, which is bias. Narrow ones average few particles, which is noise. The noise does not average out
later, because a noisy \(L\) at step \(k\) moves every particle at step \(k+1\).

## 5. The algorithm on one grid

For one grid (today's, or one repaired scenario grid):

1. **Local vol.** Refit SVI-JW on the grid and compute \(\sigma_{LV}(t, S)\) by Dupire on the slices (decided P1).
   Tabulate it on the daily time steps over the barrier's remaining life and a fixed log-spot grid.
2. **Heston inputs.** \(\rho\) and \(\xi\) come from P3's history estimates (spot-vol correlation, and the
   fast-factor vol-of-vol mapped to a Heston \(\xi\); the build states that mapping). \(\kappa\) comes from \(k_1\), and
   \(\eta\) is fixed by hand. A common normalisation is \(V_0 = \bar v = 1\): then \(V\) is a multiplicative vol factor
   around 1, and \(L\) carries the level.
3. **Initialise** \(N\) particles at \(S^i = S_0\), \(V^i = V_0\). The random numbers come from a fixed seed, and the
   same seed is used for every scenario (common random numbers).
4. **Step 0.** Every particle has the same \(V\), so \(\mathbb{E}[V \mid S] = V_0\) and \(L(0, S) = \sigma_{LV}(0,S)/\sqrt{V_0}\).
5. **For each day \(k = 0, \dots, n-1\):**
   - Estimate \(\widehat{\mathbb{E}}[V_{t_k} \mid S]\) from the particles (section 4), then set
     \(L(t_k, s) = \sigma_{LV}(t_k, s) / \sqrt{\widehat{\mathbb{E}}[\cdot]}\) on the log-spot grid. Hold it flat beyond the
     outermost bins, where there are no particles to estimate from.
   - Step every particle one day. Spot takes a log-Euler step with the leverage at its own spot,
     \(\ln S^i \mathrel{+}= (r - q - \tfrac12 L^2 V^i)\Delta t + L\sqrt{V^i}\sqrt{\Delta t}\,Z^S\). Variance takes a scheme that
     keeps it non-negative (full truncation, or Andersen's QE), with \(Z^V = \rho Z^S + \sqrt{1-\rho^2}\,Z^\perp\).
   - Store \(L(t_k, \cdot)\).
6. **Pricing pass.** Simulate a fresh set of paths with the stored \(L\) and an independent seed (also common across
   scenarios). Check the daily close against the barrier, pay the put on knocked-in paths at maturity, and discount.
   Pricing on the calibration particles would let the noise in \(L\) and the payoff come from the same draws, which
   biases the price.

The daily step matches the barrier's daily close monitoring. The Monte Carlo therefore needs no BGK shift: that
correction is for the continuous-monitoring closed form (Reiner-Rubinstein), which is the benchmark.

## 6. How we know it works

- **Vanillas reprice.** Price the grid's 25 × 5 calls with the calibrated model and report the error in vol points.
  This is the definition of a calibrated SLV, and the only check that tests \(L\) directly.
- **Pure local vol limit.** With \(\eta = 0\), \(V\) is deterministic, so \(\mathbb{E}[V \mid S] = V_t\) exactly and the
  model collapses to Dupire. The particle estimate must reproduce that, which isolates the estimator's error from the
  rest.
- **Flat-vol limit** (SPEC §B5). With a flat surface and \(\eta = 0\), the barrier price must match Reiner-Rubinstein
  with the BGK shift.
- **Against the generator.** The synthetic market's true dynamics are known, so the binning bias can be measured
  against truth. On real data this check would not exist.

## 7. What it costs and where it is fragile

**Cost.** The core loop timed here was 0.6 s for 20k paths × 252 steps and 3.1 s for 100k × 252, on one core with a
stand-in local vol. The pricing pass, the local-vol lookup and the P1 refit come on top, for today plus about 1,250
scenarios. That is about 2 hours on one core and 10 to 15 minutes on 12. P2 records the budget as about 15 minutes a day
on 12 cores, which is about 8 s per scenario. The first build measures it, and the backtest (R4) runs the full engine
only on the 232 window days, with a cheaper proxy everywhere else.

**Noise near the barrier.** Common random numbers make the scenario P&L far less noisy than the price, but not
noise-free. When a scenario changes \(L\), the same random numbers produce slightly different paths, and a path that
closed just above the barrier may now close just below it. The knock-in indicator is discontinuous, so these flips are
where scenario P&L noise lives. The build sets the number of paths so that the barrier's scenario P&L standard error is
below 2% of its ES contribution, and reports the flip rate.

**Wings.** Few particles reach deep spots, so \(\widehat{\mathbb{E}}[V\mid S]\) is poorly estimated exactly where a
down-and-in put is decided. Equal-count bins limit the noise there. Flat extrapolation of \(L\) beyond the last bin is an
assumption, and the build should report how the price moves when it is changed.

**The mixing fraction.** \(\eta\) cannot be calibrated without barrier quotes. The method fixes \(L\) for any \(\eta\), but
the barrier price depends on it, so the page shows the pure local-vol price (\(\eta=0\)) beside it and the reserve
column reports SLV minus closed-form BS.

## Reading

- J. Guyon and P. Henry-Labordère, *Being particular about calibration*, Risk, January 2012. Also in their book
  *Nonlinear Option Pricing* (2014), chapter 11.
- I. Gyöngy, *Mimicking the one-dimensional marginal distributions of processes having an Itô differential*,
  Probability Theory and Related Fields, 1986.
- L. Andersen, *Simple and efficient simulation of the Heston stochastic volatility model*, Journal of Computational
  Finance, 2008 (the QE scheme).
