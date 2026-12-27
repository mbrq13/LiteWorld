# When does a brief intervention improve a frozen Go2 controller?

*LiteWorld · Controller-conditioned counterfactual policy improvement in simulation*

## Abstract

Can a brief correction improve a pretrained quadruped after returning control
to its original gait? We evaluated two frozen Unitree Go2 controllers on
matched MuJoCo branches under six independently calibrated disturbance
families. A one-decision hindsight screen retained command changes, joint
offsets and feedback maneuvers. A recurrent predictor learned paired utility
differences. A separate risk estimate and an empirical margin allowed it
to abstain. Across 576 held-out scenario keys paired over both controllers
and averaged over three training seeds, sustained recovery rose from
77.34% to 82.52% (+5.18 percentage points, paired 95% interval 3.94 to
6.39). Gains differed between CTS100 (+10.65) and MoE-CTS137 (−0.29),
failing the prespecified joint criterion. The selector left every nominal
trajectory unchanged. At higher speeds it trailed a risk-only policy by
2.84 points while intervening far less often. Explicit controller identity
showed no consistent benefit. Matched replay locates substantial lost
opportunity in both ranking and abstention, especially for MoE. We
release the branch data, frozen predictors and evaluation code for
diagnosing when an available correction becomes a useful decision.

## 1. Question and prior evidence

A gait can recover on its own. Predicting trouble does not tell us whether a
specific correction will help, or whether control can return to that same
gait. In the [previous experiment](../skills/PAPER.md), 137 of 158 falls
of the learned system preceded the scheduled impulse. All 360 runs in
a separate crossed push study succeeded. The first comparison mixed
locomotion and recovery, while the second left no room to improve success.
We retain Guard and V2-R as historical references. We use fresh trials
throughout this study.

We ask three questions. Which short interventions can help a competitive
controller given the true continuation? How well can ten observation
frames predict that advantage? When a second decision sees the effects of
the first, does selective intervention improve sustained tracking without
material harm on nominal trials?

### Relation to other methods

[Bertsekas and Castañón](https://web.mit.edu/dimitrib/www/quiz.pdf)
and [Bertsekas](https://www.mit.edu/~dimitrib/Multiagent_Rollout.pdf)
compare decisions by executing a base policy thereafter. Exact expected
values and an available base choice give the usual rollout improvement
argument. We can compute a realized value at a simulator state. A learned
ranking given partial observations has neither that information nor a
uniform error bound. In particular, averaging maxima over realized
futures usually overstates the attainable value of maximizing an expectation
conditional on history. Policy-conditioned value functions have precedent
in [PD-VF](https://proceedings.mlr.press/v119/raileanu20a.html).
Here the controller code distinguishes two known checkpoints. It conveys
no information about similarity to a new controller.

[Recovery RL](https://arxiv.org/abs/2010.15920) evaluates constraint risk
for candidate actions and can hand control to a learned recovery policy.
[Policy switching](https://arxiv.org/abs/2112.02177v1) and
[generalized policy improvement](https://proceedings.neurips.cc/paper_files/paper/2017/file/350db081a661525235354dd3e19b8c05-Paper.pdf)
motivate comparing controllers by their value. We test only a timed
handover. [Residual RL](https://arxiv.org/abs/1812.03201v2) learns
corrections, and [Jayasinghe et al.](https://arxiv.org/abs/2603.07775)
adapt residuals under dynamics shifts. Selecting bounded maneuvers lets
us test recovery after release without learning a new gait or fitting a
dynamics model.

Matched interventions already appear in [Li's Go2 adapter study](https://arxiv.org/html/2607.21867v1)
and [RESCUE](https://arxiv.org/html/2610.13516v1). We make no priority
claim. The open empirical comparison here links the authority of four
interfaces, accuracy of counterfactual choices, and sustained two-decision
performance under two pretrained Go2 policies. Our [critical review](RESEARCH.md)
details differences in evaluation targets and evidence.

## 2. Design

The [protocol](PROTOCOL.md) at `2d80f05`, [sampling schedule](SCHEDULE.md)
and [contrasts](CONTRASTS.md) preceded calibration. We locked
[levels](../../results/cc/levels.json) at `594aa21`, specified the
[conditional training plan](FITS.md) before examining validation contrasts,
and froze the [deployment manifest](../../results/cc/deployment.json) at
`2d885b7` before testing. The [independent design review](REVIEW.md),
[decisions](RESPONSE.md), [fit audit](FIT_AUDIT.md) and
[experiment registry](../../results/cc/registry.jsonl) document the sequence.
This is a repository-based prospective plan.

### 2.1 Controllers and external benchmark

We used CTS100 and MoE-CTS137, the public Gym exports bundled with
[RoboGauge 1.1.9](https://github.com/wty-yy/RoboGauge/tree/add2c7ee0185ea8fd93d242f86e1c8cac6e9913b).
These share a backbone lineage, robot, observation convention and motor
interface. The results address two related controller families. We checked
the [authors' deployment code](https://github.com/wty-yy/go2_rl_lab),
TorchScript histories, clipping, joint order, resets and outputs.
HIM and DreamWaQ have six-frame newest-first histories and different
estimators. We verified inference but did not assume interchangeable
memory or complete training configurations. Lab exports also change gains
and scaling. See the [audit and fixtures](CONTROLLERS.md).

We evaluated the frozen policies separately using the authors'
[Stress protocol](https://arxiv.org/abs/2602.00678), preserving upstream
noise, delay, goal logic, level search, rounding and exceptions. Stress
does not supply our scheduled disturbance probes. Assigning these probes
to official goals would introduce a new trigger policy. We report official
scores for the frozen controllers only.

### 2.2 Local simulation and matching

In CPU MuJoCo 3.3.7 the Go2 starts upright at rest on a level plane.
Observations are clean with no delay. A 50 Hz policy supplies 12 targets
in FL, FR, RL, RR order. Targets equal default angles plus 0.25 times
the executed action. PD torques use gains 20 and 0.5 at 500 Hz. Inputs
are scaled angular rates, projected gravity, command, joint offsets,
joint rates and the previous executed action. Both exports use identity
normalization and a mutable five-frame buffer. Joint corrections enter
the next observation as executed. During a switch the incoming network
receives the actual five-frame history, including on return.

For each key we draw a forward command, disturbance onset and horizontal
bearing once. Keys are disjoint across splits. Controllers share draws,
but generally reach different states. Pairing of actions is **within**
a controller. Each branch starts with the same integration state, model
parameters, contact solver warm start, forces, histories, action, time
and accumulated scores. There are no further random draws. The original
policy resumes after 15 control ticks (0.30 s) and receives the history
created by the intervention. We keep the original command as the target.

A shift begins at tick 75–79. At tick 85 the monitor can abstain, edit
the command, apply a bounded joint offset, apply one of three feedback
laws, or temporarily switch gaits. The [simulation contract](PHYSICS.md)
specifies all 13 choices. Test policies decide again at tick 105 on their
own resulting history using the eligible bank. Every trajectory ends
before tick 185. The second correction ends at tick 120 at the latest,
leaving 0.80 s of unassisted execution before the final scoring window.
The simulator schedules probes and masks terminated states. This design
does not test continuous event detection.

### 2.3 Endpoints

A fall occurs at the first physics step with clearance below 0.16 m or
body-up cosine below 0.5. Survival requires no fall. Sustained success
also requires mean body-frame planar velocity error at most 0.35 m/s,
mean absolute yaw rate at most 0.6 rad/s and upright cosine always at
least 0.85 over the last 25 ticks (0.50 s). This allows heading drift.
We also report raw terminal error, survivor-only error, maximum inclination
and absolute mechanical joint work. Survivor averages can select different
trials. Lower work can reflect an earlier fall.

For success S, survival L and intervention count N we score

$$G = S + 0.25 L - 0.10 \\bar e - 0.02 N.$$

Here the terminal mean uses per-tick errors capped at 2 m/s, assigning
2 from the fall tick onward. In the first impulse blocks, 11 branches
reset numerically after an absorbing fall. Before inspecting comparisons
we [amended](AMENDMENTS.md) integration to disconnect motor torque from
the next physics step after failure, continue passively and abort on clock
reset or nonfinite work. Replaying all 1,248 branches reproduced success,
survival, utility, onset and fall exactly at both horizons
([comparison](../../results/cc/amendment_check.json)). We kept the
original blocks separately. Earlier calibration tails and official
RoboGauge runs remain unchanged.

### 2.4 Calibration and screening

Each policy first passed 32/32 nominal checks. We screened five severities
per family with 16 common calibration keys each and used the permitted
single expansion for five families. The target was pooled success closest
to 50%, preferring lower severity on ties and avoiding excessive early
failures. We kept ceiling conditions in every pooled estimate. Validation
used 48 new keys per family, each paired across policies.

![Frozen-policy calibration](../../results/cc/calibration.png)

| Locked shift | Physical change | Validation CTS | Validation MoE | Pooled |
|---|---|---:|---:|---:|
| Impulse | 48 N·s over 20 ms | 91.67% | 87.50% | 89.58% |
| Sustained force | 165 N for 0.60 s | 14.58% | 27.08% | 20.83% |
| Friction | Foot coefficient 0.4 to 0.2 | 100% | 100% | 100% |
| Payload | 15 kg co-moving mass at trunk COM | 60.42% | 100% | 80.21% |
| Actuator | All motor gains halved | 47.92% | 100% | 73.96% |
| Support | Floor drops 4 cm until natural touchdown | 100% | 100% | 100% |

The [independent check](../../results/cc/validation.csv) met the minimum
of two families in the 20–80% band, force and actuator. No trial failed
before tick 85. Across 576 trials there were 51 falls and 79 surviving
tracking misses. Friction and support provided no discrimination on this
endpoint, even at more severe calibration levels. The strong policy
dependence of the payload and motor results limits pooled interpretation.

The models' XML motor ranges are inactive. On the first eight calibration
keys per gait [substep traces](../../results/cc/physical_trace.csv) exceeded
those reference ranges in 11/16 impulse, 15/16 force and 8/16 payload trials.
These ranges are not hardware ratings. This is a simulation stress test
with unusually strong perturbations. No hardware inference follows.

### 2.5 Counterfactual estimand and training

At probe t, let H denote ten observable frames through the current input,
c the original policy, and a a candidate. We estimate

$$A_c(H,a) = \\mathbb E[G(a \\rightarrow c) - G(0 \\rightarrow c) \\mid H,c].$$

Each target uses the same physical state for both returns and a nominal
tail through the same endpoint. Potential future interventions are absent
from the label. At test time the first gain plus the second gain equals
the realized two-decision utility difference because the second no-op
reproduces the first branch. We check equality of every intermediate
metric. A greedy hindsight policy can see outcomes at each reached probe.
It does not enumerate pairs of actions. Local regret is the best available
utility minus chosen utility at a reachable probe. A false intervention has
nonpositive gain. A missed opportunity has positive available gain and
nonpositive realized gain, including abstentions.

We fit action-specific outputs from the ten frames and a controller code,
without event labels, privileged state or explicit probe time. A matched
feedforward comparison crosses paired versus absolute utility with ID
enabled versus masked. The same matched continuations supply both targets.
Other comparisons include a fixed instability trigger for the catch
maneuver, a model minimizing candidate failure probability and source-only
predictors with frozen source normalization and disabled ID. Transfer
shares the jointly developed bank and architecture.

Pilots used 960 first decisions and 240 AdamW updates per seed. We selected
by realized one-decision utility on 384 new policy histories. For the next
960 histories per arm we used either nominal control or that seed's
unthresholded pilot to reach the second probe, regenerated all candidate
labels there and refit from scratch for 480 updates on 1,920 rows.
This single aggregation round borrows state collection from
[DAgger](https://proceedings.mlr.press/v15/ross11a.html) and cost-to-go
comparisons from [AggreVaTe](https://arxiv.org/abs/1406.5979).
The acquisition policy differs from the final conservative policy on
741, 826 and 808 of 960 prefixes for seeds 11, 29 and 47. This tests
one update under policy-induced shift. It cannot establish convergence
or measure aggregation under the exact final selector.

For conservative selection a separate risk network must predict failure
probability at most 0.5 and no higher than for abstention. The feasible
maximum must exceed a calibrated utility margin. On 576 independent keys
with one prescribed controller and nominal-history probe per key, we
maximized mean realized gain including abstentions minus 2.5 empirical
standard errors across seven fixed margins. A positive adjusted value
and at least 16 actions were required. This is an empirical
[selective decision](https://proceedings.neurips.cc/paper_files/paper/2017/file/4a8423d5e91fda00bb7e46540e2b0cf1-Paper.pdf)
rule. It estimates variability of aggregate gains and lacks the coverage
assumptions of [SPIBB](https://proceedings.mlr.press/v97/laroche19a.html).
It offers no per-state uncertainty bound or formal safety guarantee.
[Learning details](LEARNING.md) and [fit plan](FITS.md) specify all losses
and thresholds.

### 2.6 Inference

The single primary contrast is **static conservative minus frozen** on
all in-distribution (ID) keys, including failures before the first probe.
There are 96 keys per family with speed 0.45–0.85 m/s. The descriptive
out-of-distribution (OOD) test uses 48 per family at 0.90–1.00 m/s.
Only speed changes. We include 160 independent nominal sham keys with
both probes. For a learned method we average training seeds within key,
pair policies and methods, and equally weight the six families. We
bootstrap whole keys within family 10,000 times for percentile intervals.
These intervals condition on training data and the three fitted seeds.
They do not include variation from recollection and retraining.

Success requires an estimated gain of at least 5 percentage points (pp),
a positive lower paired 95% bound, nonnegative mean change on each
controller and both sham checks. A sham key is harmed if any paired seed
and gait loses a success. Its exact one-sided 95% binomial upper bound
must be at most 2%, which permits zero harmed keys here. The one-sided
95th paired percentile for added mean sham error must be at most
0.03 m/s. Supporting comparisons are descriptive. No multiplicity-adjusted
claims follow from their intervals.

## 3. Results

### 3.1 Official Stress

On all 63 terrain–friction cells per policy, CTS100 scored **0.553935**
and MoE-CTS137 **0.673432**. The explicit selected-level term accounted
for 0.118571 of the 0.119497 difference. The difference cannot be
interpreted as tracking quality at matched difficulty. Flat scores were
0.664233 and 0.664211. The largest gap was on backward stairs (+0.312756).
[Full component results](STRESS.md) include tracking, limits, power,
orientation, smoothness, friction and ZMP margins. Independent aggregation
from 2,381 native seed records reproduced both scores exactly. We kept
all roll errors, resets, null slope cells and a MoE search acceleration
warning. The two jobs consumed a combined 11.60 CPU core-hours.

### 3.2 Intervention authority

A library qualified on validation with a pooled gain of at least 5 pp
and a positive lower paired 95% bound on utility. Abstention and the large
success weight make the second condition weak. These are feasibility
checks using known futures.

| One correction | CTS gain (pp) | MoE gain (pp) | Pooled (pp) | Utility gain [95% interval] |
|---|---:|---:|---:|---:|
| Command | 16.67 | 3.82 | 10.24 | .129 [.105, .153] |
| Joint | 17.36 | 5.21 | 11.28 | .140 [.114, .166] |
| Feedback | 15.97 | 4.51 | 10.24 | .129 [.104, .154] |
| Temporary switch | 6.94 | 2.08 | 4.51 | .067 [.048, .087] |
| Eligible union | 20.83 | 7.64 | 14.24 | .172 [.144, .199] |

![Validation success and intervention headroom](../../results/cc/authority.png)

Switching failed the magnitude criterion. The remaining eleven actions
plus abstention raised validation success from 446 to 528 of 576
(+14.24 pp, 95% interval 11.81 to 16.67) and survival by 42 trials.
The best utility-maximizing constant per policy on those same data
gained only 2.43 pp. Independently replaying the oracle's action
frequencies within controller had expected utility gain −0.0058.

**Horizon choice mattered.** Moving the endpoint from tick 185 to 135
changed the winner on 139/576 histories. Pooled within-state pair
ordering had Kendall’s τ-b of 0.210. Short-horizon winners gained 0.0205
when rescored at full length, leaving 0.1513 regret against the full
winner. [Authority data](../../results/cc/authority.json) include
overlaps, action counts and paired intervals.

### 3.3 Architecture and cost

| Pilot | Action rate | Success | Utility | Regret |
|---|---:|---:|---:|---:|
| Direct | 90.28% | 81.42% | .995984 | .140913 |
| Eleven quantiles | 31.68% | 81.42% | 1.008137 | .128760 |
| Pairwise ranking plus regression | 89.50% | 81.60% | .998150 | .138746 |
| GRU | 84.29% | 82.90% | 1.013852 | .123044 |

The [pilot means](../../results/cc/pilots.csv) selected a 96-unit GRU.
The utility lead over quantiles was small. Selection data cannot establish
architecture superiority. Final static margins were 0.4, 0.4 and 0.2.
All aggregate margins were 0.4.

Each comparison arm was charged 23,376,000 training physics steps or
35,078,400 with selection and calibration. Sharing exact duplicates across
methods reduced total collection for training, selection and margins to
53,992,800 steps. The 42 fits used 17,280 updates, 50.74 s logged fit time
and at most 44.8 MB of allocated GPU memory on a GTX 1650. The limiting
cost was simulation. The selective static decision took 1.53–2.60 ms
median across seeds and at most 3.42 ms at the 95th percentile over
384 warm batch-one calls per seed on one CPU thread. This excludes
sensing, base inference and simulation. See [latency](../../results/cc/latency.csv)
and [budgets](../../results/cc/budget.csv).

### 3.4 Held-out primary contrast

The selective static rule raised sustained recovery from **77.34% to
82.52%** in distribution. The estimated gain was **5.18 pp** (paired
95% interval 3.94 to 6.39). The data support a positive pooled effect.
The lower bound falls below the practical target. The seed-specific gains
were 5.21, 4.95 and 5.38 pp. The direction differed by controller.

| Controller | Frozen | Selective static | Change in pp [95% interval] | Actions per eligible probe |
|---|---:|---:|---:|---:|
| CTS100 | 68.23% | 78.88% | +10.65 [8.22, 13.02] | 17.13% |
| MoE-CTS137 | 86.46% | 86.17% | −0.29 [−0.87, 0.29] | 2.24% |
| Both | 77.34% | 82.52% | +5.18 [3.94, 6.39] | 9.68% |

The negative MoE point estimate violates the prespecified requirement
that both controller means be nonnegative. Its interval includes zero.
**The joint improvement criterion failed.** We keep the primary method
and decision rule unchanged throughout the analysis.

All 1,152 ID trials reached the first decision. Across the three repeated
fits, the selector saved 221 CTS outcomes and lost 37. On MoE it saved
six and lost eleven. Halving motor gains on CTS accounted for 134 of the
179 net additional successes. Adding payload on CTS contributed another
38. These are repeated outcomes on the same scenarios across seeds.
The two cells together explain most of the pooled estimate, making it
sensitive to the assumed frequencies of disturbances and controllers.

The first action alone gained 0.05629 utility versus −0.00033 for
independent allocation at the same within-controller action frequencies.
The average second gain was −0.00003. The first correction therefore
accounts for nearly all of the utility change. This is an average over
histories induced by the first action. Individual second decisions could
help or hurt.

### 3.5 Measurement and model diagnostics

An independent [audit](FIT_AUDIT.md) reconstructed the checkpoint bindings,
pilot decision and 19,008 calibration choices. It also found a problem in
the locked normalization. Ten of 2,736 distinct second training histories
had extreme previous-action channels, all on already failed MoE impulse
trajectories. Motors were passive but the networks kept producing outputs.
The static training standard deviations on these channels were 181–3,870
versus 0.71–1.86 on reachable rows. Computing moments on absorbing rows
before clipping compressed the ordinary previous-action signal.

In a post hoc [input sensitivity check](../../results/cc/memory.csv) on
selection histories, replacing previous-action inputs with their training
means changed 16 of 1,152 raw choices for static fits and 43 for aggregate
fits, versus 741 for the first-round GRU pilots. Replacing joint angles
changed 706, 725 and 729 respectively. This is evidence of low sensitivity
to those action channels in the final predictors. It cannot quantify how
a different normalization would affect recovery. We did not refit after
test access.

### 3.6 Two-decision comparisons

The ID and faster-command tests contain 576 and 288 independent scenario
keys respectively. Success includes every trial. Action rate divides actions
by reachable decisions. For each learned system we average over fits, with
no voting. The risk policy minimizes predicted failure over the entire bank.
The selective rules additionally consider estimated utility and can abstain.

| Policy | Success ID | Success faster | Action rate ID | Action rate faster | ID utility gain | ID mean local regret |
|---|---:|---:|---:|---:|---:|---:|
| Frozen | 77.34% | 66.49% | 0% | 0% | .0000 | .1829 |
| Heuristic | 76.65% | 66.49% | 11.86% | 11.67% | −.0142 | .1891 |
| Candidate risk | 83.13% | 73.78% | 75.39% | 70.82% | .0314 | .1309 |
| Absolute return, masked ID | 81.02% | 71.41% | 81.02% | 92.19% | .0064 | .1455 |
| Absolute return, with ID | 80.99% | 71.06% | 80.05% | 91.58% | .0054 | .1471 |
| Direct paired, masked ID | 82.75% | 73.26% | 91.75% | 92.37% | .0228 | .1359 |
| Direct paired, with ID | 81.94% | 73.44% | 89.28% | 91.06% | .0139 | .1409 |
| Static GRU | 82.64% | 72.34% | 83.55% | 90.00% | .0236 | .1368 |
| **Static GRU, selective** | **82.52%** | **70.95%** | **9.68%** | **9.77%** | **.0563** | **.1265** |
| Aggregated GRU | 83.19% | 72.28% | 84.22% | 80.50% | .0344 | .1297 |
| Aggregated GRU, selective | 82.38% | 66.90% | 5.80% | 3.95% | .0591 | .1250 |
| Greedy hindsight | 95.66% | 93.06% | 11.81% | 17.13% | .2137 | .0000 |

![Paired success contrasts](../../results/cc/effects.png)

The [summary](../../results/cc/summary.csv), [intervals](../../results/cc/intervals.json),
[seed results](../../results/cc/seed.csv) and [family table](../../results/cc/families.csv)
retain the disaggregated estimates. Regret uses each method's own reached
histories. It cannot be subtracted directly across methods to infer an
end-to-end effect.

On faster commands the primary gain was 4.46 pp [3.41, 5.44], comprising
8.91 pp on CTS and zero on MoE. The three seed gains were 4.17, 3.99 and
5.21 pp. The mean ID gain from the first decision alone was 4.86 pp,
with 0.32 pp added by the second. At higher speed the corresponding gains
were 0.98 and 3.47 pp. Although the average ID utility increment from
the second decision was negligible, its effect on success depended on speed.

### 3.7 Survival, tracking and nominal performance

| Condition and policy | Survival | Terminal error (m/s) | Error among survivors | Mean peak tilt (rad) | Work (J) |
|---|---:|---:|---:|---:|---:|
| ID frozen | 91.84% | .254 | .220 | .266 | 259.69 |
| ID selective | 93.61% | .236 | .207 | .259 | 260.50 |
| Faster frozen | 85.59% | .378 | .282 | .287 | 323.24 |
| Faster selective | 86.52% | .352 | .260 | .276 | 323.02 |
| Sham frozen and selective | 100% | .138 | .138 | .052 | 137.93 |

[Failure timing](../../results/cc/timing.csv) shows zero falls before onset
or before the first decision on all three held-out splits. Conditional and
unconditional first-probe success therefore coincide. Of 1,152 ID frozen
episodes, 16 fell between probes, 78 fell from tick 105 onward and 167
survived but missed the sustained endpoint. The paired ID survival gain
was 1.77 pp [0.81, 2.75]. Mean raw error fell by 0.018 m/s [0.013, 0.023]
and work changed by +0.81 J [−0.69, 2.32]. The error measure does not
certify progress along a fixed world heading.

On 160 sham keys, the primary rule abstained at all 1,920 scheduled
decisions across controllers and fits. All 320 base episodes succeeded.
No key was harmed, yielding an exact one-sided upper bound of 1.855%.
Added error was identically zero. Both [nominal checks](../../results/cc/decision.json)
passed. Every comparator also achieved 100% sham success. The risk policy
acted at 85.05% of sham decisions and averaged 154.16 J versus 137.93 J
for frozen control. These short clean trials cannot exclude rare harm.

### 3.8 What did the predictor learn?

The [matched feedforward contrasts](../../results/cc/contrasts.csv) provide a
check on attribution. With ID masked, learning paired gains instead of
absolute returns improved ID success by 1.74 pp [0.67, 2.84] and faster
success by 1.85 pp [0.64, 3.07]. With ID enabled the corresponding estimates
were +0.95 [−0.17, 2.05] and +2.37 [1.04, 3.65] pp. Adding explicit ID to
the paired predictor changed success by −0.81 [−1.50, −0.14] and +0.17
[−0.93, 1.33] pp. There is no consistent benefit from explicit ID here.
History can already distinguish gaits. These contrasts do not isolate the
effect of ID in the recurrent selector. The experiment holds the deployed
tail fixed and therefore cannot estimate a causal benefit over training
with a deliberately mismatched tail.

With source-only GRUs the ID change for training on CTS was +9.55 pp on CTS
and −2.49 [−4.17, −0.81] on MoE. Training on MoE yielded +1.16 pp on MoE
and +2.31 [−0.69, 5.32] on CTS. At higher speed the cross-controller gains
were +0.69 and +9.26 pp respectively. These are unfiltered transfers with
a shared development procedure. They do not establish zero-shot reliability.

Aggregation changed selective success relative to static by −0.14 pp
[−0.95, 0.69] on ID and −4.05 [−5.03, −3.07] at higher speed. On the
latter split the unfiltered aggregate and static rules achieved 72.28%
and 72.34%. The larger divergence appears after risk filtering and
separate margin calibration. This comparison changes the training states
for both predictors and the resulting calibration. It does not isolate a
single cause. [Second-probe records](../../results/cc/shift.csv) stratify
actions, changes in success and clipping by previous maneuver.

### 3.9 Where opportunities were lost

On ID, 58.05% of primary interventions yielded nonpositive net utility.
The selector missed 76.59% of reachable positive-utility opportunities.
The corresponding faster-command rates were 56.89% and 83.91%. These
figures count the intervention cost. A nonpositive gain need not imply a
fall. The [prediction audit](../../results/cc/prediction.csv) gives
candidate errors, realized gains and rankings. Across seeds, mean
first-probe Kendall's τ-b on ID was .139 for CTS and .102 for MoE.
At higher speed those values fell to .040 and .048. For CTS the
candidate failure [Brier score](../../results/cc/risk_bins.csv) increased
from .093 to .351, indicating substantially poorer probability predictions.

To distinguish missed **successes** from missed utility, we added an
exploratory decomposition after observing the ID comparisons. Each row
below counts first-probe histories with frozen failure and at least one
successful correction. We repeat histories across three fits, assigning
each to exactly one outcome in the order used by the deployed rule.

| Condition | Available | No positive score | Risk excludes all positive scores | Below or at margin | Chosen but failed | Saved |
|---|---:|---:|---:|---:|---:|---:|
| CTS ID | 417 | 59 | 84 | 66 | 31 | 177 |
| MoE ID | 144 | 23 | 67 | 48 | 2 | 4 |
| CTS faster | 288 | 14 | 30 | 143 | 80 | 21 |
| MoE faster | 81 | 15 | 35 | 29 | 1 | 1 |

An opportunity removed by a filter need not have been correctly ranked.
On MoE ID the raw winner saved 42 outcomes but lost 26 successes.
The risk-filtered winner saved 19 and lost 17. After the margin, four
saves and one loss remained. The second decision further reduced net
MoE success. The [stage counts](../../results/cc/attrition.csv) and
[matched opportunities](../../results/cc/opportunity.csv) evaluate each
probe with a nominal tail. These are diagnostics on fixed histories.
Changing the first action would also change the second history.

An exploratory [paired comparison to risk](../../results/cc/selective_vs_risk.csv)
found a selective success difference of −0.61 pp [−1.82, 0.58] on ID
and −2.84 pp [−4.40, −1.27] at higher speed. On ID the selective rule
gained .0248 utility over risk and used 1.303 fewer actions per episode.
The prespecified action charge alone contributes .0261 of that difference.
The utility result depends on how a user values overrides. The ID success
interval does not establish equivalence.

## 4. Discussion

The intervention library had authority on both controllers. The main
limitation on MoE was converting that authority into useful choices. The
raw winner gained −.0069 mean first-probe utility on ID against +.0912
available with hindsight. Filtering removed many harmful choices along
with most potential saves. On CTS, benefits concentrated in persistent
motor and payload changes. Under faster commands, weaker ranking and
risk predictions coincided with lower capture of first-probe opportunities.
A favorable pooled estimate therefore depends on which controller and
disturbance are encountered.

Three interpretations remain open. First, the oracle sees hidden state
and future outcomes. A finite proprioceptive history may not identify
persistent dynamics or velocity error well enough to reproduce that
choice. Second, estimation error and the distorted input scales can
also explain poor ranking. We lack an information-matched optimal critic
to separate these explanations. Third, state collection under the pilot
does not cover the final policy's distribution in the same proportions.
A single update is weak evidence about repeated policy iteration.

The experiment supports selective improvement on CTS in this simulator.
It does not support a general improvement claim across the two controllers,
a safety guarantee, or superiority over risk-only control. The controller
lineage, short trial length, fixed event timing, inactive motor limits,
clean sensing and narrow speed shift limit external validity. The locked
study ends here without further architecture search or residual RL.
A future test of preprocessing or different thresholds requires fresh
evaluation scenarios.

## 5. Reproducibility

The [guide](REPRODUCE.md) covers environment setup, offline verification,
simulation and independent refitting. The [archive](../../results/cc/replay.zip)
contains matched histories, outcomes and draw identifiers, including the
separately retained pre-amendment blocks. The [registry](../../results/cc/registry.jsonl)
records 274,967,550 physics steps across 15 completed internal collection
stages. This count excludes upstream Stress, interrupted work, verification
and rendering. Sharing reached histories required 9,389 ID, 5,477 faster
and 2,457 sham second states for 36 policies including seed variants.

The [learned comparison](../../results/cc/learned.mp4) uses seed 11 and
the first ID examples of a save, loss, unresolved failure or successful
abstention where present for each controller. That seed produced no MoE
saves. [Clip keys and counts](../../results/cc/learned_clips.csv) make
this selection explicit. The [CTS](../../results/cc/cts_diagnostic.mp4)
and [MoE](../../results/cc/moe_diagnostic.mp4) validation films use
hindsight across the full screening bank, including the discarded switch.
[Diagnostic keys](../../results/cc/diagnostic_clips.csv) identify the first
save or first eligible trial in each displayed family. These films
illustrate mechanisms and are not frequency estimates.
