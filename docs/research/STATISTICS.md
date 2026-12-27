# Testing whether waiting improves recovery

**Proposed CPU pilot, baseline `9862e7a`.** The decision is whether to
fund a larger study of one scheduled correction. No experiment is registered
or run here. The [theory](THEORY.md) distinguishes information, physical
delay and the value of routing. The prior [negative decision](../cda/DECISIONS.md)
stands. Keep historical tests quarantined and campaign splits **109–111
sealed**, including their keys, outputs and evaluation paths.

## What the existing development evidence permits

Recounting [split 112](../../results/cda/timing_trials.csv), join by
`(key, controller)` across probes, require identical baseline success,
and take the larger of the two binary oracle outcomes for the union.

| At 185 N, 32 keys | Frozen | Oracle 82 | Oracle 90 | Union | Late only |
| --- | ---: | ---: | ---: | ---: | ---: |
| CTS100 | 19 | 31 | 28 | 31 | 0 |
| MoE-CTS137 | 21 | 30 | 26 | 30 | 0 |

All 128 rows count, including the MoE failure before tick 90. For
each gait, zero late-only wins in 32 independent keys leaves a one-sided
95% upper bound of 8.94% under IID sampling. The [timing audit](../cda/timing_review.md)
also shows how few keys favor early action. A strong case for searching
more clocks on *physical headroom alone* is missing. More evidence at
decision time might still improve a finite learner's choice.

On the separate [split 116 force rows](../../results/cda/early_force_decisions.csv),
join by key, controller and fit, subtract reference success from `paired`,
then take the mean of six differences per key. The SD is the sample SD
across 48 such means, before severity stratification.

| Reference | Wins / losses in 288 pairs | Keys with nonzero mean | Mean, pp | Key SD, pp |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 11 / 12 | 17 | −0.35 | 15.18 |
| Candidate risk | 13 / 13 | 18 | 0.00 | 13.75 |

The paired versus frozen SD by gait was 13.68 pp for CTS and 25.18 pp
for MoE after averaging fits. These are planning illustrations for a
different contrast. Neither archive evaluates learned waiting. Keep their
results separate from all new estimates.

## Three quantities that acquisition can change

1. **Yield.** In a pool sampled for labeling, report the fraction of keys
   with frozen failure and at least one successful edit, early-only and
   late-only wins, expert disagreements with different payoffs, and each
   count per million *actual* simulation substeps. A key with some bad
   actions may already have a good default. Report saves and harms separately.
2. **Target risk or value.** Fix a distribution $P$ over scenarios before
   acquisition. For policy $\pi$ let $f_\pi(Z)$ be its realized success
   averaged over controllers for key $Z$, with all randomness specified.
   $J_P(\pi)=E_P f_\pi$ includes pre-probe failures and waits ending in
   failure. A prediction loss uses a separately fixed measure over clock,
   action and history, e.g. equally weighted probes and bank entries on
   the frozen prefix with a specified failure mask. For a live-only mean
   divide the weighted numerator by the weighted live probability and
   report both. Such a loss need not track deployed value.
3. **Value of the acquisition procedure.** At fixed charged budget $B$,
   estimate $E[J_P(\hat\pi_{q,B})-J_P(\hat\pi_{u,B})]$ for targeted
   and uniform allocation with identical downstream training. Average
   over independent training draws and fitting randomness using a common,
   independent evaluation panel. One acquisition and three fits only
   support a conditional comparison. More discordant labels per hour
   alone cannot establish better control.

### Importance weighting and its limits

For a future training experiment, draw a stratum $s$ with target mass
$p_s$ from the predictable proposal
$q_r(s)=\rho p_s+(1-\rho)v_r(s)$ on draw $r$, then a **fresh** key from
$P(\cdot\mid s)$. Here $v_r$ is a distribution based on completed draws,
e.g. smoothed prior counts of payoff-changing disagreements per unit cost.
Log the proposal before drawing, the realized stratum, random seed and
cost. Require $0<\rho\le1$ and never select on hidden unlogged outcomes.
With the whole two-clock panel observed for each drawn key, put
$w_r=p_{s_r}/q_r(s_r)\le1/\rho$. At fixed sample count $n$,

$$
\hat J(\pi)=n^{-1}\sum_{r=1}^n w_r f_\pi(Z_r),\qquad
E[w_r f_\pi(Z_r)\mid\mathcal H_{r-1}]
=\sum_s p_s E_P[f_\pi\mid s]=J_P(\pi),
$$

where $\mathcal H$ is acquisition history and $\pi$ is fixed independently
of these draws. The same identity applies to a paired difference or
fixed loss. If sampling also depends on the observed prefix within a
stratum, the stratum ratio alone is insufficient. For an IID stream of
target prefixes labeled with Bernoulli probability $r(X)>0$, use
$1\{\text{labeled}\} f/r(X)$ averaged over **all** arrivals. For a
fixed finite pool of $N$ equiprobable keys sampled without replacement,
use $N^{-1}\sum_{\text{included}}f_i/\Pr(i\text{ included})$, with
design inclusion probabilities. Draw probabilities and inclusion
probabilities differ.

If sampling actions too, multiply each observed loss by its target
action probability divided by its actual conditional sampling probability.
For a deterministic policy this is a match indicator over the logging
propensity. For a trajectory use the product along the matched path,
including wait decisions. Paired targets require joint observation
probabilities or a separately justified difference of estimators.
A full bank on a common frozen prefix avoids these action weights.
A partial bank maximum is generally biased downward for realized oracle
success. No reweighting identifies missing support, a different simulator
or post-edit histories never collected.

Report weight range, stratum counts, $\mathrm{ESS}=(\sum w)^2/\sum w^2$,
unweighted and weighted losses, and sensitivity to large weights.
Self-normalization and clipping trade bias for stability. The identity
does not justify evaluation on the same adaptively selected training data
after fitting. A random sample count stopped by runtime can bias a ratio.
Use a fixed draw schedule for the identity, reserve a worst-case cost
envelope and report actual charges. Evaluate frozen systems on an
independent target panel without importance weights.

**Why target disagreement?** For an observed paired difference $F$ and
fixed proposal $q$, the second moment of one weighted draw is
$\sum_s p_s^2 E[F^2\mid s]/q_s$. Cauchy–Schwarz gives the equal-cost
minimum at $q_s\propto p_s\sqrt{E[F^2\mid s]}$ for positive second
moments. For one binary pair this uses the square root of discordance.
For a key average it uses the second moment of that average, including
covariance. For fixed stratified counts and costs $c_s$, minimizing
$\sum_s p_s^2\sigma_s^2/n_s$ under $\sum_s c_s n_s=B$ instead gives
$n_s\propto p_s\sigma_s/\sqrt{c_s}$ by a Lagrange multiplier. Neither
allocation optimizes the value of retraining. A high-disagreement proposal
is a heuristic to test against uniform sampling.

**A finite-class bound.** For a fixed set of $M$ candidate causal
policies and success in $[0,1]$, each centered weighted term is a
martingale difference in a conditional interval of width at most
$1/\rho$. Applying the conditional Hoeffding moment bound successively
gives a two-sided tail at most $2\exp(-2n\rho^2 x^2)$ for a fixed
policy's mean error. Union bound over the set. With probability at
least $1-\delta$, the weighted empirical maximizer satisfies

$$
J_P(\pi^*_{\rm set})-J_P(\hat\pi)
\le \frac{2}{\rho}\sqrt{\frac{\log(2M/\delta)}{2n}}.
$$

Insert the two empirical estimates and drop their nonpositive difference
to obtain twice the uniform error. Approximate optimization adds its
tolerance. Comparison with a Bayes policy also requires approximation
error. This conservative bound can exceed one. It neither covers arbitrary
networks trained on those same observations nor proves an advantage of
targeted sampling. [Importance-weighted active learning](https://arxiv.org/abs/0812.4952)
addresses selective labels, [counterfactual risk minimization](https://proceedings.mlr.press/v37/swaminathan15.html)
addresses variance under logged feedback, and [rollout sampling](https://arxiv.org/abs/0805.2015)
studies allocating simulations across states. Here a draw buys a correlated
panel and the independent unit is a scenario.

**Separate acquisition ablation, only after a useful policy exists.**
Replace only panel C below. Compare uniform severity sampling with the mixture above using
$\rho=1/2$, a common charged uniform warm-up of 12 keys, then three
batches of 12. Use frozen development experts to define disagreement
as different endpoint success between early and late routes on either
gait. In each stratum set $v$ proportional to
$(1+\text{disagreeing keys})/(2+\text{drawn keys})$ divided by mean
charged substeps from earlier batches. Balance the warm-up four per
severity. Include it with unit weights under equal target masses.
Use the 48-key mean weighted squared loss in the ridge fit, retaining
the same penalty and using feature scales frozen on B in both arms for
this ablation. Charge the same full-panel budget ceiling to both. If
realized costs differ, report those differences alongside the fixed-count
comparison and withhold a claim of equal realized cost.
Compare weighted and unweighted training on identical targeted draws
to isolate reweighting. Charge proposal fitting, scouting, discarded
keys, retries, restores and all branches to each arm. Repeat the entire
draw with independent acquisition seeds, pairing the warm-up across
arms per replicate. Report every replicate and separate variability
across acquisitions from evaluation-key uncertainty. This extension
does not enter the pilot gate.

## Minimal prospective test

Use uniform data for the first question. Hold the [capped interface and
ordered bank](../../src/liteworld/campaign/physics.py) fixed, including
no-op and excluding switch. Use both native actors, a single 15-tick
edit at most, opportunities 82 and 90 and the [tick-205 sustained success
endpoint](../cda/protocol.md) against the original command. Use the
[development sampler](../../src/liteworld/campaign/screen.py) with
30-tick sustained pushes, equal mass at 170, 185 and 200 N, and separately
sampled zero-force sham. No explicit wait fee for the primary endpoint.
Report survival, raw tracking error, energy, latency, coverage and simulator
utility with and without the action charge. This tests a scheduled
force mixture. It cannot establish general event detection.

Commit a fresh disjoint namespace, immutable key list, simulator and actor
hashes, bank, code, seeds, gates and analysis before collection. Reject
collisions against all earlier allocations by descriptor, without
generating reserved keys. Keep all descendants of a key together.

| Panel in order | Force keys | Sham keys | Sole use |
| --- | ---: | ---: | --- |
| A | 48 | 0 | Fit action experts and screen authority |
| B | 24 | 24 | Freeze abstention cutoffs and verify nominal baseline |
| C | 48 | 0 | Fit routing between frozen experts |
| D | 48 | 32 | One untouched diagnostic validation |
| Total | 168 | 56 | 224 independent scenarios |

For each key and gait collect the frozen path, snapshot both probes, and
branch the 11 edits at each live probe. Require exact no-op replay,
consistent overlapping frames and identical onset, speed and bearing
across matched cells. Verify restore in reversed order, including actor
memory, applied forces, caps, failure mask and endpoint. An early edit
ends decision making. Only waiting reaches the unedited late history.
Force no-op after failure and retain every scheduled key. Verify selected
branches against direct policy rollouts on a prespecified subset, including
a wait and an early edit if present. Quarantine missing, duplicate,
nonfinite or mismatched records and stop until repaired from identical
inputs. Never replace hard cases.

A full panel has at most 10,752 clock-action records, counting both
no-ops. Reusing one frozen path per gait costs at most
$2\times10[205+11(123+115)]=56{,}460$ integrated substeps per key,
or 12,647,040 total before audit reruns. Two independent prefixes with
separate no-ops cost 13,565,440 total before checks. Endpoint `steps`
includes the shared prefix and cannot simply be summed. Log actual
integrations, CPU time, memory and wall time including checks. No GPU.
For C and D only the fixed policies' chosen branches and frozen controls
are required if savings matter. Lock that choice before collecting and
omit unavailable oracle diagnostics.

### One candidate and matched alternatives

- Fit three action experts on A. **E** observes ticks 73–82 and acts at
  82. **P** observes the same early input and commits at 82 to a named
  action at 90. **L** waits, observes ticks 73–90 and chooses at 90.
  All use the same causal feedback inside a named action. Train P on
  all early-live keys, coding all choices as no-op after an intervening
  fall. For L, fit on late-live histories. Include a P sensitivity fit
  restricted to L's exact training rows to check this selection effect.
  Keep failed waits in policy scoring. Use the [campaign GRU](../../src/liteworld/campaign/learning.py)
  with behavior inputs, no explicit ID, paired success loss, 320 updates
  **per expert**, training-only normalization, seeds 11, 29 and 47.
  Supporting 18 frames requires adapting the current ten-frame shape
  check. Equalize recurrent steps by repeating the final frame of E and P
  eight times at the end, after estimating scales on real frames.
  Record recurrent steps and test that altering the future cannot affect
  early outputs.
- On B per expert and fit freeze a strict gain cutoff at the maximum of
  zero, the largest live sham score and the higher empirical 70th percentile
  of live force maxima. Use eligibility at decision time (82 for E and P,
  90 for L). No-op wins ties. Report actual intervention rates.
  Use the same experts for every routing contrast. Freeze a second set
  with absolute failure cross-entropy in place of paired regression,
  with identical capacity, updates, cutoff procedure and seeds.
- **Candidate G** chooses between E and L at 82. For each fit on C regress
  realized L minus E success on the eleven early paired action scores with
  an intercept, training-standardized features (SD floor 0.03) and ridge
  penalty $0.1\|\beta\|_2^2$ added to mean squared error, intercept exempt.
  Wait iff the prediction is strictly positive. Include all early-live
  histories even when waiting fails. Fit an identical gate between E
  and P to test routing without new observations, and an E/L gate using
  the risk experts. No model selection or validation tuning.
- Compare G with frozen, E, L, P, the E/P gate, both fixed-clock risk
  rules and the risk gate. Include a myopic rule taking E when it would
  edit, otherwise waiting for L, and a randomized route independent of
  the prefix with C's wait frequency per fit. Evaluate the latter in
  expectation using both branches. Also report the best fixed action
  and clock by A success with no-op then early bank order breaking ties.
  Use the same rules on sham. Neither stratum nor future reachability is
  a policy input.
- E and L are components of G. These contrasts isolate timing conditional
  on those fits. The risk gate matches total deployed expert count and
  training allowance. For a compute-matched single clock include a
  two-member score ensemble at each fixed clock using 320 updates per
  member, seeds $s$ and $s+1000$, averaging before B calibration.
  Give it the same C ridge step to predict its proposed edit's gain
  over no-op, vetoing nonpositive predictions. Report plain and vetoed
  versions. Count all labels and tuning. For coverage sensitivity match
  fixed-rule cutoffs to G's C edit rate by nearest attainable rate on C
  subject to the sham cutoff, ties to fewer edits. Keep unmatched results
  and realized D rates. Do not match on D.

At fixed policies, $J(L)-J(P)$ estimates the incremental value of access
to late inputs for these learners. $J(P)-J(E)$ estimates the effect of
changing execution clock with early information and separately trained
experts. Their sum equals $J(L)-J(E)$. Also delay E's exact selected
action to 90 to isolate physical timing without relearning. $J(G)-J(E)$
and $J(G)-J(L)$ measure adaptive routing gains. These empirical contrasts
can be negative even where the corresponding optimal information value
is nonnegative. Separate route frequencies, forced failures, saves,
harms, abstention on rescuable keys and incorrect edits. A gate using
new inputs only after waiting can still overfit early scores.

## Inference, power and decisions

For each comparator, difference paired successes within key, controller
and fit. Average fits, then controllers, then keys within severity,
then the three severities equally. Report each gait, seed and leave-one-fit-out
mean. Use [paired_effect](../../src/liteworld/campaign/statistics.py)
with severity as stratum and common whole-key bootstrap draws across
contrasts (PCG64 9401, 10,000 replicates, linear 2.5% and 97.5% quantiles).
Report win/loss counts and nonzero key counts beside intervals. Preserve
both probes, all methods, fits and gaits under one index. This conditions
on training. Never count 288 pairs as independent. On a single deterministic
binary comparison under IID keys also show exact paired discordance
tests. Avoid applying a binomial test to averaged fractional differences
or assuming exchangeability across fixed severity strata. A zero-width
bootstrap interval with no discordance is uninformative about unseen
outcomes.

For planning a single two-sided 5% comparison at 80% power, use
$n\simeq(2.802\,\sigma/\Delta)^2$ independent keys with key-difference
SD $\sigma$ and effect $\Delta$ in probability units. For binary pairs
with discordance $d$, variance is $d-\Delta^2$. Using $d$ alone gives
the conservative normal approximation below, rounding sample sizes up.

| Assumed discordance | Approx. 95% half-width at 48 | 80% detectable effect at 48 | Keys for 5 pp | Keys for 3 pp |
| ---: | ---: | ---: | ---: | ---: |
| 10% | 8.95 pp | 12.79 pp | 315 | 873 |
| 20% | 12.65 pp | 18.09 pp | 629 | 1,745 |
| 40% | 17.89 pp | 25.58 pp | 1,257 | 3,490 |

At the archived pooled and MoE SDs versus frozen the analogous detectable
effects are 6.14 and 10.18 pp. For averaged or stratified contrasts plan
with $\sum_s p_s^2\sigma_s^2/n_s$ for the variance of the mean. Estimate
joint power separately by simulating whole vectors of paired contrasts
and sham outcomes under plausible alternatives, including worse discordance
and seed variability, before allocating a larger panel. At a true gain
of exactly 5 pp the point threshold alone passes roughly half the time
under a symmetric continuous estimator. Marginal 80% power versus zero
cannot promise 80% power for the conjunction.

**Suggested gates for this pilot only, using unrounded values**

1. Before fitting, require replay integrity, at least 90% frozen success
   on B sham and 20–80% frozen success on A force per gait, at most 10%
   failed by the first probe and at least 5 pp unconditional union rescue
   over frozen with positive paired lower 95% bound per gait. If absent,
   stop and report the limitation. This screen uses A only for opportunity,
   with no choice among banks. Do not require late-only oracle wins.
2. On D require G to gain at least 5 pp pooled over frozen, positive
   lower paired 95% bounds pooled and per gait, and no negative pooled
   seed effect. Require positive lower pooled bounds against **both**
   fixed clocks E and L, P, the risk gate, fixed risk E and L, the
   plain and vetoed E and L ensembles, the A-selected constant and
   the myopic rule. For evidence consistent with useful new information
   also require positive lower bounds for L versus P and G versus the
   E/P gate. Report all contrasts. No choice of a favorable comparator
   after seeing D. Treat the joint screen as a conjunction and all other
   comparisons as exploratory. Avoid separate discovery claims from
   marginal intervals.
3. On D sham require zero keys losing any frozen success across any
   gait or fit, and a one-sided paired 95% upper bound on pooled raw
   tracking error increase of at most 0.03 m/s. Even if clean,
   $1-0.05^{1/32}=8.94\%$ exceeds the 2% harm limit. At zero harms
   the exact one-sided bound first falls below 2% at 149 IID keys.
   Retain the [prior 320-key standard](../cda/protocol.md) and exact
   bound for any later confirmation on **new** keys.

A failed gate stops scaling under this design. Wide uncertainty is
inconclusive about equivalence. Passing justifies at most a fresh,
powered preregistration. Neither outcome releases any campaign final split.

## How a positive result could mislead

- Extra computation, a different action rate or a delayed feedback pulse
  could explain the gain. Check the ensemble, coverage controls and delayed
  E before crediting inference. Fixed tick 205 gives earlier edits longer
  to settle. Report release-to-end duration and a prespecified longer
  common endpoint sensitivity separately if collected.
- Force onset is confined to a narrow window. The clock itself may solve
  detection. On fresh development data test independent onset jitter,
  sham and an unseen disturbance family before generalizing. Preserve
  identical information and simulation budgets for competitors.
- A controller that never acts may look safe. Report the number of actions
  per gait, opportunity-conditioned behavior and net gains including
  failed waits. One controller or one training draw can drive the average.
- An acquisition strategy can improve apparent yield by oversampling a
  narrow easy-to-rescue region. Inspect held-out target performance,
  weights, support and cost per learned save. Reopening validation after
  a failure turns it into development data. Record every attempted arm
  and require fresh keys for any revision.
