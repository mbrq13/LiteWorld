# Can a short correction improve recovery under a particular frozen controller?

This targeted review of primary papers and released code examines the
[protocol](PROTOCOL.md) at `2d80f05` on 26 December 2026. Suggestions for
the PI leave the protocol unchanged. The review reports no new experiments
and makes no priority claim.

## The gap and the test

The key uncertainty is **how much of the benefit visible in hindsight can
be realized from the robot's observations when control returns to the
original gait**. A corrective action that helps CTS100 may interfere with
MoE-CTS137. The two policies can also reach different states under the same
disturbance. Even a perfect forecast of trouble under nominal control leaves
open which correction helps, whether doing nothing is better, and whether
the benefit persists after release.

Earlier LiteWorld studies already [branched from common states](../cf/PAPER.md)
and [learned to select short recovery maneuvers](../skills/PAPER.md). In the
latter study only 29.5% of optimal action labels survived replay with the
deployment planner. That motivates matching the continuation. It does not
isolate a controller effect, and those courses contribute no trials here.

The proposed contribution is an empirical comparison on two released Go2
controllers under six perturbation families. Scheduled decisions at ticks
85 and 105 follow perturbation onset at ticks 75–79. The experiment links
three quantities that can disagree.

| Question | Evidence that would answer it | Limit on interpretation |
|---|---|---|
| Can this interface help? | On independent validation keys, branch each command, joint, feedback or switch library against nominal at tick 85. Report sustained saves by family and controller. | Hindsight feasibility for one correction of 15 ticks with this tail. Failing all screens stops learning and leaves other timings, sequences and actions open. |
| Can the learner choose well? | On matched histories, count saves, harms and missed saves, measure regret against the available actions and compare with fixed and frequency-matched choices. | A good predictor or a large oracle gain alone cannot establish useful allocation. The last two controls are recommendations below. |
| Does the system improve recovery? | The primary comparison is the static conservative selector against frozen control on all held-out in-distribution keys, with the second decision on the system's own history. | This tests the combined system. Attributing the gain to controller identity needs a separate controlled contrast. |

The prespecified practical target is **at least +5 percentage points** in
sustained recovery with a positive lower paired 95% bound, no mean decline
on either controller and both sham limits on lost success and added error.
An estimate of +5 points with a lower bound just above zero supports the
sign more strongly than the magnitude. A miss leaves the criterion unmet.
A wide interval can still include worthwhile improvement. Transfer, shifted
conditions and secondary methods remain descriptive.

## Closest evidence

**Matched interventions already exist.** [Li, arXiv 2607.21867v1](https://arxiv.org/html/2607.21867v1)
tests frozen locomotion adapters. The Go2 scale-prefix study replays
alternatives with a common direct-control continuation. The broader audit
separates gains over a cross-fitted constant action from gains over a
randomized mixture having the selector's action frequencies. The archived
example reports 5.2% headroom and 0.55% allocation gain on its own objective.
Those percentages cannot be read as recovery points. Li also refits learners
in source-cluster resamples. Here the prospective extra evidence concerns
sustained tracking after disturbance, several different control interfaces,
two explicit base identities and two deployed decisions.

[Ahmedt-Aristizabal et al., RESCUE, 2610.13516v1](https://arxiv.org/html/2610.13516v1)
restore simulator and policy state in manipulation, compare continuation
with scripted recovery, and evaluate when an alarm still permits useful
action. Changing the intervention changes the recoverable set. This
precedes both the state-restoration argument and the distinction between
alarm accuracy and intervention value. The scheduled Go2 probes address
choice after a known time window. They cannot validate an onset detector or
estimate a latest recoverable time.

**Prior work already targets rapid recovery under a frozen policy.**
Jayasinghe et al.'s [Residual Control for Fast Recovery from Dynamics
Shifts, 2603.07775v1](https://arxiv.org/abs/2603.07775v1) was revised as
[Stability-Aligned Residual Adaptation, v2](https://arxiv.org/html/2603.07775v2).
The September revision updates fast and slow residual heads online and
regulates the correction's size, direction and gains around a frozen policy.
It tests persistent actuator, mass and friction shifts, including on a
simulated Go1. Its TTR-50 measures steps to regain half the smoothed reward
drop, censored at 4,500 steps. Table 1 shows that faster threshold crossing
and better steady-state performance can favor different methods under
actuator degradation. A finite correction followed by an unassisted
tracking window answers a different question. A threshold on predicted
gain provides no stability certificate.

## What the predictor estimates

Let `c` denote the original controller, `h` the ten observed frames, `z`
the complete simulator and controller state at a scheduled probe, and `w`
the remaining exogenous realization. Let `U_c(z,a,w)` score a short option
`a` followed by controller `c` with all later overrides disabled. Option
`0` leaves nominal control in charge. For each probe and horizon the label
and its conditional mean are

```text
D(a)     = U_c(z,a,w) - U_c(z,0,w)
Q(h,c,a) = E[U_c(z,a,w) | h,c]
A(h,c,a) = E[D(a) | h,c] = Q(h,c,a) - Q(h,c,0)
```

All alternatives must share the same pre-action history and sampling
distribution. Under that condition a perfect mean-return critic makes
exactly the same ranking as a perfect mean-advantage critic. Pairing may
cancel shared variation or change finite-sample fitting error. Its
incremental value is testable. A lower quantile of the paired difference
generally differs from a difference of marginal quantiles. The probability
of beating nominal also ignores the size of gains and losses.

For a fixed action set, `E[max_a D(a) | h,c] >= max_a A(h,c,a) >= 0`.
The left side lets the chooser see hidden state and future outcomes.
The middle term is the best mean gain available using only `h` and `c` on
this distribution. One realized branch per option at a single state can
measure hindsight opportunity without identifying that middle term.
The oracle-to-learner gap also includes estimation, optimization and
abstention costs. It cannot by itself diagnose missing sensors.

### Related algorithms and what carries over

| Primary source | Relevant precedent and consequence |
|---|---|
| [Bertsekas & Castañón, 1999](https://web.mit.edu/dimitrib/www/quiz.pdf) and [Bertsekas, April 2020 revision, §1, Eq. 1.2](https://www.mit.edu/~dimitrib/Multiagent_Rollout.pdf) | Standard rollout compares a first choice using the base policy's expected cost-to-go. Treat the correction as a macro-action and include time and scoring history in the state. With exact values and the base choice available, the greedy decision can always match or improve on the base in expectation. Estimated values on partial histories lack that guarantee. |
| [Dimitrakakis & Lagoudakis, 0805.2015v2](https://arxiv.org/abs/0805.2015v2) and [Scherrer, ICML 2014](https://proceedings.mlr.press/v32/scherrer14.html) | Supervised action selection from sampled rollouts and approximate policy iteration already address noisy action comparisons, state coverage and propagated error. Report how often the winning action changes at the shorter horizon and the loss when rescored at the original horizon. |
| [Chang, Givan & Chong, parallel rollout, 2004](https://engineering.purdue.edu/~givan/papers/deds01.pdf), [Chang, 2112.02177v1](https://arxiv.org/abs/2112.02177v1) and [Barreto et al., NeurIPS 2017, Theorem 1](https://proceedings.neurips.cc/paper_files/paper/2017/file/350db081a661525235354dd3e19b8c05-Paper.pdf) | Parallel rollout evaluates multiple tails. Policy switching chooses a policy's action by its value in the current state. Generalized policy improvement maximizes over policy action-values. Here a switch borrows a second gait for 0.30 s, then returns to the original gait. The scorer lacks a uniform bound on action-value error. |
| [Raileanu et al., PD-VF, ICML 2020](https://proceedings.mlr.press/v119/raileanu20a.html) and [Tang et al., PeVFA, AAAI 2022](https://cdn.aaai.org/ojs/20820/20820-13-24833-1-2-20220628.pdf) | PD-VF conditions value on policy and environment embeddings. PeVFA takes a policy representation alongside state and optionally action. A two-level identifier can distinguish known checkpoints. It encodes no similarity to an unseen controller. |
| [Thananjeyan et al., Recovery RL, RA-L/ICRA 2021, 2010.15920v2](https://arxiv.org/html/2010.15920v2) and [Roth et al., 2504.19322v2](https://arxiv.org/html/2504.19322v2) | Recovery RL estimates discounted constraint risk for a proposed action under a continuation policy, uses prior violation data and switches to a separate recovery policy. Roth et al. predict action consequences and failure using geometry and history for planning. Compare a candidate-specific risk score on the same actions. A nominal alarm plus a fixed rescue tests a weaker rule. |
| [Yang et al., 2203.02638v1](https://arxiv.org/html/2203.02638v1), [Chen et al., ROAM, PMLR 330, 2026](https://proceedings.mlr.press/v330/chen26a.html) and [Shield-Loco, 2606.07193v1](https://arxiv.org/abs/2606.07193v1) | Legged systems already use recovery takeover and release, value-based selection and adaptation of pretrained behaviors during an episode, and predictive filtering of foot contacts with online physics search, respectively. Report what decisions remain available without adaptation or simulator access at inference. |
| [Johannink et al., 1812.03201v2](https://arxiv.org/abs/1812.03201v2) and [Wan et al., 2605.27046v3](https://arxiv.org/abs/2605.27046v3) | RL has learned additive corrections to feedback control and thermal-state-dependent residuals on quadrupedal locomotion. Selecting among engineered joint biases measures their authority. A negative screen leaves learned residual policies untested. |

### What “conservative” can mean here

- [Kakade & Langford, ICML 2002](https://www.hunch.net/~jl/projects/RL/aoarl/Final.pdf)
  mix a current policy with an approximate greedy update. [Robust baseline
  regret, NeurIPS 2016](https://proceedings.neurips.cc/paper/2016/hash/9a3d458322d70046f63dfd8b0153ece4-Abstract.html)
  compares policies under uncertainty sets built from model error bounds.
  A margin on predicted option advantage implements neither update.
- [Laroche et al., SPIBB, ICML 2019, Theorem 2](https://proceedings.mlr.press/v97/laroche19a.html)
  constrain the learned policy to retain baseline probabilities for
  insufficiently sampled state-action pairs in the tabular Πb variant.
  The theorem bounds baseline-relative performance loss with high
  probability under its sampling and MDP assumptions. It does not bound
  individual falls. [Scholl et al., 2208.00724v1](https://arxiv.org/abs/2208.00724v1)
  identify a guarantee problem specifically for [Soft-SPIBB](https://arxiv.org/abs/1907.05079v1)
  and show how demanding informative bounds can be. Here a simulator
  supplies alternative outcomes directly, nominal control can itself
  fail, and nearby continuous histories need not have similar outcomes.
- [Geifman & El-Yaniv, NeurIPS 2017](https://proceedings.neurips.cc/paper_files/paper/2017/file/4a8423d5e91fda00bb7e46540e2b0cf1-Paper.pdf)
  evaluate error among accepted decisions against coverage.
  [Sawarni et al., AISTATS 2026](https://proceedings.mlr.press/v300/sawarni26a.html)
  model an explicit abstention reward. Here abstention has a measurable,
  state-dependent outcome. Plot intervention fraction against harm among
  interventions, missed gains among abstentions and unconditional utility.
  Report zero denominators as undefined. Evaluate the action selected
  **after** maximizing across candidates, since selection favors positive
  prediction errors.
- [Seo et al., 2505.00779v2](https://arxiv.org/abs/2505.00779v2) calibrate
  epistemic uncertainty in latent dynamics and incorporate it in
  reachability analysis. A low predicted utility quantile can reflect
  variation in outcomes even under a well-known model. It cannot certify
  model accuracy under shift. Separate margin calibration from final
  evaluation and show how both coverage and harm change under shift.

### Whose states and whose continuation?

[Ross, Gordon & Bagnell, DAgger, AISTATS 2011](https://proceedings.mlr.press/v15/ross11a.html)
aggregate expert labels on states visited as the learner takes control.
[SafeDAgger, 1605.06450v1](https://arxiv.org/abs/1605.06450v1) predicts
disagreement with a reference to economize on queries. Disagreement alone
does not measure harm.
[Ross & Bagnell, AggreVaTe, 1406.5979v1, Algorithm 1](https://arxiv.org/pdf/1406.5979v1)
is a closer precedent. Try an action on a visited history, return control
to a reference and learn from its cost-to-go.
[Chang et al., LOLS, ICML 2015](https://proceedings.mlr.press/v37/changb15.html)
explicitly distinguish learner roll-in and mixtures of reference and
learner rollouts. Here the reference is a fallible frozen gait. Relabeling
second probes addresses changed histories. It leaves the first-probe
target evaluated with subsequent overrides disabled. A single collection
round does not establish a no-regret result.

## RoboGauge provenance and reproduction boundary

[Wu et al., RSS XXII, paper 156](https://roboticsproceedings.org/rss22/p156.html)
and [2602.00678v4, §IV and Table II](https://arxiv.org/html/2602.00678v4)
pair MoE locomotion with multidimensional assessment across terrains,
levels and randomizations. The paper describes six metrics and hierarchical
scoring. Its Go2 hardware evidence concerns the authors' controllers
and evaluation. It cannot validate a new corrective overlay.

| Source inspected | Material distinction |
|---|---|
| [Project](https://robogauge.github.io/) and [paper bundle, f116b00](https://github.com/robogauge/code/tree/f116b00a934262348f41cbfd0d07cc4cb6fbf8d8), 31 January 2026 | Includes training, [RoboGauge 1.1.1](https://github.com/robogauge/code/blob/f116b00a934262348f41cbfd0d07cc4cb6fbf8d8/RoboGauge/setup.py) and C++ deployment code. The [MoE configuration](https://github.com/robogauge/code/blob/f116b00a934262348f41cbfd0d07cc4cb6fbf8d8/RoboGauge/robogauge/tasks/robots/go2/go2_moe_config.py) names a file ending in `137k_0.6745.pt`. |
| [Standalone evaluator, add2c7e](https://github.com/wty-yy/RoboGauge/tree/add2c7ee0185ea8fd93d242f86e1c8cac6e9913b), [1.1.9](https://github.com/wty-yy/RoboGauge/blob/add2c7ee0185ea8fd93d242f86e1c8cac6e9913b/pyproject.toml), 5 October 2026 | The [changelog](https://github.com/wty-yy/RoboGauge/blob/add2c7ee0185ea8fd93d242f86e1c8cac6e9913b/UPDATE.md) documents velocity and friction fixes, a model rename, added ZMP and friction margins and a terrain-weighting fix. The latter affected summary metrics and left the final Stress score unchanged. The [CTS](https://github.com/wty-yy/RoboGauge/blob/add2c7ee0185ea8fd93d242f86e1c8cac6e9913b/robogauge/tasks/robots/go2/go2_config.py) and [MoE](https://github.com/wty-yy/RoboGauge/blob/add2c7ee0185ea8fd93d242f86e1c8cac6e9913b/robogauge/tasks/robots/go2/go2_moe_config.py) defaults here are `go2_cts_max2_100k.pt` and `go2_moe_cts_137k_0.6739.pt`. Both local hashes match the [archived manifest](../../results/cf/gauge_assets.sha256). A name change alone says nothing about a weight change. |

The [Go2 wrapper](https://github.com/wty-yy/RoboGauge/blob/add2c7ee0185ea8fd93d242f86e1c8cac6e9913b/robogauge/tasks/robots/go2/go2.py)
forms 45 inputs from angular velocity, projected gravity, scaled command,
joint angles relative to defaults, joint rates and previous action. It
does not feed measured planar base speed. The [MoE wrapper](https://github.com/wty-yy/RoboGauge/blob/add2c7ee0185ea8fd93d242f86e1c8cac6e9913b/robogauge/tasks/robots/go2/go2_moe.py)
also unpacks auxiliary outputs. Both supply 12 scaled position targets at
50 Hz. The [simulator](https://github.com/wty-yy/RoboGauge/blob/add2c7ee0185ea8fd93d242f86e1c8cac6e9913b/robogauge/tasks/simulator/mujoco_simulator.py)
computes PD torques. A joint-target offset and a direct torque correction
therefore have different meanings.

Keep [upstream evaluation](https://github.com/wty-yy/RoboGauge/blob/add2c7ee0185ea8fd93d242f86e1c8cac6e9913b/robogauge/tasks/pipeline/base_pipeline.py)
separate, including its goal updates, noise and delay settings, reset logic
and scoring. Record exact task, mode, settings and raw output. A Single
run checks an integration path. Only the full corresponding procedure
produces a Stress score. The custom level-ground task scores the original
request even during a command correction. Its tracking errors in physical
units cannot be compared numerically with normalized benchmark scores.

## Prospective review for the PI

### Before interpreting the oracle

**The utility screen adds little independent evidence.** Under the stated
formula, clipped error costs at most 0.20 and two interventions cost at
most 0.04. Even the lowest possible sustained success scores at least
1.01. A survivor missing the tracking criterion scores between 0.01 and
0.25. A failure scores at most zero. Thus the hindsight maximizer always
chooses a sustained success when available. It cannot lose an existing
success, and including nominal makes every utility increment nonnegative.
With survival and success unchanged, an extra intervention needs a
reduction above 0.20 m/s in mean clipped error to beat nominal.

For example, with exactly 32 paired keys in each of six families, +5 points
requires at least 20 additional successes among 384 controller trials,
hence at least 10 distinct keys with positive utility gain. In a stratified
percentile bootstrap the probability of drawing none is at most
`exp(-10) < 0.000046` since a family with `k` positive keys contributes
`(1 - k/32)^32 <= exp(-k)`. A positive lower percentile is then nearly
automatic. Keep the gate as an authority screen. Report library sizes,
overlap of saved cases and success by controller. Freeze the rule for
multiple passing libraries before selection. A selected maximum over
libraries is optimistic. A first-probe oracle gives no upper bound on
what two interventions could achieve.

**Check who can actually be saved.** Pooled 50% success could be 100% for
one gait and zero for the other. Show each calibration curve, validation
cell, number of pre-decision losses, and both unconditional and reachable
denominators. Keep all keys in the primary result. Distinguish transient
pushes from disturbances still active in the last 25 ticks. The endpoint
measures tracking over 0.5 s without ever crossing a failure threshold.
It includes trajectories that never lost tracking and excludes stand-up
after failure. Show sustained tracking, survival, work and error separately.
Calibration enriches borderline conditions and cannot estimate field rates.

### Before attributing a learned gain

1. **Separate ID from the target.** Comparing unconditioned returns with
   conditioned paired advantages changes two factors. If attribution
   matters, cross ID present/absent with absolute return/paired advantage.
   Subtract predicted nominal return before applying the same decision
   rule to the absolute models. Match histories, candidate semantics,
   architecture, rows, updates, seeds and calibration procedure. Check for
   ID leakage through action labels, scaling and per-controller thresholds.
   Compare with and without a margin at matched intervention rates as well
   as at locked deployment thresholds. The comparison within a target
   tests the incremental value of explicit ID beyond history. A precise
   null result there would weaken the ID claim even if the full selector
   beat frozen control. Matched scenario keys pair
   disturbances across gaits. They do not hold physical histories fixed
   across gaits.
2. **Separate allocation from action frequency.** Select a constant choice
   including nominal on development data for each controller and probe.
   On a complete matched branch table, compare the selector's mean utility
   with `sum_a p(a) mean_i U_i(a)`, where `p` is its empirical action mix
   including abstentions within that controller and probe. This removes
   state dependence while preserving marginal frequencies. A tie suggests
   a global bias could explain the gain. This diagnostic evaluates a fixed
   set of histories. A closed-loop randomized comparator would need its own
   roll-ins and a mix frozen before testing.
3. **Make transfer interpretable.** A source-only fit leaves an unseen ID
   embedding untrained. Predeclare a common encoding such as omitting ID
   in both source training and transfer. Freeze normalization, action
   mappings and margins. A switch to “the other gait” changes physical
   meaning across directions and may expose the target policy during
   source collection. Disclose such access or exclude switches from a
   strict unseen-controller claim. Two related exports support only a
   narrow transfer test.

### Before trusting replay and inference

- **Verify the decision boundary.** Match uninterrupted nominal execution
  as well as replay order. Preserve both policies' histories during switches
  under a specified update rule, the normalized executed previous action,
  pending targets, random streams, perturbation clock, model parameters and
  score accumulators. Release to the original weights with branch-specific
  memory. Restoring the nominal hidden state at release fabricates a history.
  Declare tick ordering, velocity frame, error averaging interval and
  post-failure scoring. Avoid exposing a candidate-modified observation as
  the common pre-decision input.
- **Check the two decisions jointly.** For the realized first and second
  choices `a,b`, full-episode scoring gives the exact identity
  `U(a,b) - U(0,0) = [U(a,0) - U(0,0)] + [U(a,b) - U(a,0)]`.
  The second bracket uses the history induced by `a`. A second-probe
  label from the nominal path cannot replace it. Comparing the tick-135
  winner at tick 185 changes the terminal tracking window as well as the
  forecast duration. Report long-horizon regret, ties and reversals.
  Account for simulator ticks, unique keys and branch labels as well as
  updates when comparing aggregation with static training.
- **Keep inference at the scenario level.** Assign all related branches to
  one split. Resample whole keys within family, retaining both controllers,
  all methods and all seeds. Preserve any shared parent realization across
  families if keys reuse disturbances. Averaging three fits before
  resampling estimates uncertainty over scenarios conditional on those
  fits. Show seed variation separately. Neither controller's nonnegative
  sample mean proves population noninferiority. Freeze the primary library,
  selector and margins before test access.
- **Specify both sham limits and their units.** Require both one-sided
  upper bounds to pass, on loss of sustained success (2 points) and
  increase in mean tracking error (0.03 m/s). Define the aggregation over
  policies and fits and the interval method for nonzero discordances
  prospectively. With zero keys showing any lost success, the exact
  one-sided 95% binomial upper bound is `1 - 0.05^(1/n)` for independent,
  identically distributed keys. It is 1.855% at 160 keys and needs at
  least 149 keys to fall below 2%. Count each key once across policies
  and fits. This conservative any-harm bound also bounds mean net loss.
  It says nothing about continuous error degradation or shifted scenarios.

The strongest defensible positive conclusion would be that a specified
selector improves sustained recovery for this pair of gaits and scheduled
simulation distribution while meeting the sham criteria. The strongest
negative conclusion depends on where the test fails. Limited authority,
poor allocation and harmful repeated decisions call for different follow-up
experiments. None establishes general impossibility, hardware safety or a
new policy-improvement theorem.
