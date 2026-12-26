# When does counterfactual risk supervision help a frozen quadruped controller?

*LiteWorld · empirical study · working paper, December 2026*

The [recovery study](../recovery/PAPER.md) extends this draft with first-event replay, active acquisition and a separate low-level test.

## Abstract

We investigate whether alternative outcomes from a shared physical state improve risk-based command selection for a frozen Unitree Go2 gait. We collect 30,000 six-step branches from 5,000 training states, train direct and recurrent estimators with three independent initializations and compare them to conventional supervision. At equal window count, the direct counterfactual estimator ranks discordant action pairs more accurately than the conventional estimator (64.3% versus 57.1%). When we also match simulator costs, the ordering reverses (49.0% versus 59.1%). Across 2,760 primary closed-loop trials the direct method scores 79.7% success against 80.6% for the conventional baseline. The paired difference is −0.83 percentage points (95% interval −2.50 to +0.83). Both have 43 falls in 360 trials. Follow-up tests with matched simulation costs, a stronger planner and two external policies do not establish improved robustness. The results show why action ranking, attainable headroom and closed-loop outcomes require separate tests.

## 1. Introduction

A safety predictor can recognize a likely collision but still be unable to select an effective response. In [LiteWorld V1](../REPORT.md) the original training set contained no falls. In [V2](../v2/REPORT.md), visual prediction helped detect barriers, yet adding risk cost produced the same 101 successes and 17 falls as the otherwise matched visual planner. A proprioceptive planner with geometric protection completed 103 of 120 attempts. The V2 risk controller fell in 15 of 20 combined trials. Differences in command authority and training replication prevented stronger attribution.

We ask whether **action contrasts at the same physical state** improve a deployable risk filter. The primary hypothesis requires a positive paired success interval over conventional training, no observed fall increase and at least 95% of comparator progress. The second hypothesis tests the marginal effect of pairwise supervision on identical branch data. The [study protocol](PROTOCOL.md) specifies these comparisons. The [planner](FOLLOWUP.md) and [budget](BUDGET.md) extensions are exploratory. They use separate control seeds.

## 2. Related work

[Li](https://arxiv.org/abs/2607.21867) already frames the question of whether a frozen gait benefits from a command adapter in terms of reachable counterfactual improvements and allocation. [Perceptive forward dynamics](https://arxiv.org/abs/2504.19322) predicts failures and motion for planning. [Shield-Loco](https://arxiv.org/abs/2606.07193) optimizes contact references using physics-based lookahead. [Predictive Safety Curricula](https://arxiv.org/abs/2609.37070) changes the distribution of safety-critical training experience. [Recovery RL](https://arxiv.org/abs/2010.15920) separates recovery and task behavior. [Distributional PPO](https://arxiv.org/abs/2309.14246) varies risk preference over return distributions.

[WMP](https://arxiv.org/abs/2409.16784), [RMA](https://arxiv.org/abs/2107.04034) and [PETS](https://arxiv.org/abs/1805.12114) motivate temporal fusion, history-based adaptation and model disagreement. [RoboGauge](https://roboticsproceedings.org/rss22/p156.html) provides an independent goal and scoring implementation. Our narrower question concerns the cost and utility of training on paired alternatives across model classes. The [implementation review](RESEARCH.md) details overlaps, incompatible interfaces and reproduction boundaries. We make no claim of architectural novelty.

## 3. Method

### 3.1 Branching and feasibility

At a 10 Hz decision boundary we retain MuJoCo integration state, model perturbations, controller history and last action, recent sensor frames and the future exogenous schedule. For each anchor we restore the same physical state and compare six admissible commands held for 0.6 s. All see the same scheduled changes and pushes. A branch ends at a fall or the horizon. Outcomes include event flags, motion, displacement and recovery. The deployable model receives only observation history and a proposed command prefix. The [data specification](DATA.md) includes an executable replay.

The short-horizon oracle first minimizes the binary union of fall and contact, then prefers forward progress. In a second diagnostic we restore a validation episode at 1.4 s, execute one of nine velocity plans or the original depth policy, then return control to that policy through 6 s. The oracle selects the best realized trajectory. These finite searches measure avoidability within their candidate sets. Failure of every sampled alternative cannot prove physical impossibility.

### 3.2 Estimation and loss

The encoder observes ten 48-channel proprioceptive and action samples, including ideal body velocities and clearance, and three pooled depth frames. M1 predicts each lead directly from the encoded history and a masked command prefix. M2 propagates an 80-unit GRU for six imagined steps. M3 averages the two sets of physical outputs and calibrated event probabilities and charges for their disagreement. This design makes fusion a separate intervention without additional representation training.

For event type e, let h(e,t) be the predicted conditional hazard at tick t. We compute the cumulative risk as one minus the product of the survival probabilities. The objective adds three terms.

- Binary cross entropy on valid hazards through the first occurrence of each event within the window.
- A 0.12-weighted normalized multistep squared error on nine physical channels and two world displacement channels, masked at termination.
- A 0.025-weighted pairwise logistic loss. For a sibling pair where i experiences an event and j avoids it, the loss is softplus of the cumulative log odds of j minus those of i. The mean uses only discordant pairs by event type.

An unranked model drops the last term. Conventional supervision uses single observed futures from the V2 exploration dataset with the same direct network. Both conventional and paired predictors use the same branched validation set for early stopping and logistic calibration. The nominal comparison matches training windows, model class, optimizer and maximum update budget. It changes source coverage, command distribution and branching together. The unranked comparison isolates the ranking loss. The physical cost comparison also matches approximate transition counts.

### 3.3 Intervention

The nominal navigation rule back-projects local depth to detect obstacles. The intervention evaluates up to 12 constant plans including that rule, fixed command offsets and two longitudinal variants of the rule. Steering follows the rule while an obstacle is tracked. The controller executes the first command and replans after 100 ms. A [common objective](../../src/liteworld/cf/control.py) prices tracking, body stability, predicted progress, deviation and slew. Risk is weighted 0.18 for instability, 1 for fall and 0.7 for contact, with 0.4 times model disagreement. This is an expected severity proxy with fixed consequence weights. There is no learned mechanical damage label.

Validation compares the mean penalty, a 35% blend with marginal Bernoulli CVaR at 0.8, and an empirical chance rule requiring fall probability below 0.18 and contact below 0.22. The latter falls back to the bounded minimum-severity action if none passes. All objectives achieved 16/24 successes. Mean and tail produced six falls each. The chance rule produced seven and invoked fallback 57 times. [Mean utility](../../results/cf/selection.json) narrowly won 0.5814 to 0.5802. No method offers a safety guarantee.

## 4. Experimental setup

We used MuJoCo 3.3.7 at 500 Hz, a 50 Hz frozen CTS gait and a 10 Hz intervention. All internal methods start immediately with the same external reference and absolute bounds, and correction radii of ±0.36, ±0.65 and ±0.54 in longitudinal, lateral and angular velocity. Historical model weights are unchanged. We reran their planners with the common authority. The different search procedures and lookaheads still make comparisons between planner families system comparisons.

The [pilot](../../results/cf/pilot.json) had 504 anchors. The [full collection](../../results/cf/full.json) contains 625 training, 64 validation and 80 predictive test sources. Each contributes four uniform and four event-enriched anchors. One of six branches is nominal. Training yielded 576 anchors with different binary failure outcomes, including 329 in the focused stratum. The pilot had suggested the opposite ordering. Calibration uses validation probabilities. Risk metrics include average precision (stepwise PR area), Brier score and ten-bin expected calibration error. Repeated contacts are excluded from first-contact metrics. The combined action-ordering measure includes all windows and weights each discordant pair equally, with half credit for ties.

Internal control spans six matched families with 20 seeds each. Flat ID, mass increase, low friction, motor derating, noisy observations on rough ground and a combined course share switch and push times of 1.6 and 3.4 s. The last family overlaps parts of the training distribution. Mass and friction include explicit extrapolation. A goal requires crossing 4.1 m within a ±0.75 m lane by 6 s and avoiding falls and contacts throughout. An unsuccessful attempt costs six seconds. Collision or fall zeroes effective progress. After a fall the remaining velocities count as zero and the body as unstable. Scoring uses the external target. See the [per-episode records](../../results/cf/learned_episodes.csv).

Bootstrap intervals use 10,000 paired draws. For control we average over fits and course families within each seed. For predictive concordance we resample whole source episodes with all anchors and recompute the ratio of correct to discordant pairs. We report fit dispersion separately. Intervals are conditional on the learned weights. Three fits cannot resolve the population distribution of training randomness.

## 5. Results

### 5.1 Can the robot choose a safer action?

Among 640 held-out anchors, only 64 had discordant outcomes. Nominal commands failed on 123 anchors and a finite oracle failed on 102. Thus 21 of 123 nominal incidents were avoidable in this bank. Braking alone reduced the failure rate from 19.2% to 17.7% while cutting effective advance from 0.371 to 0.269 m. In the [longer validation search](../../results/cf/validation_oracle.csv), the oracle reduced falls from seven to four on eight mixed courses, but reached only one goal. Unmodified Depth reached none.

| Estimator | Concordance ± fit SD | Selected failure | Effective m | Fall AP | First-contact AP | Fall Brier |
|---|---:|---:|---:|---:|---:|---:|
| Conventional | .571 ± .074 | .206 | .413 | .574 | .893 | .040 |
| Direct M1 | .643 ± .004 | .202 | .382 | .503 | .867 | .045 |
| Recurrent M2 | .611 ± .021 | .206 | .330 | .537 | .869 | .042 |
| Hybrid M3 | .643 ± .026 | .204 | .372 | .530 | .876 | .043 |
| Unranked | .582 ± .038 | .204 | .418 | .498 | .862 | .045 |
| Without depth | .624 ± .043 | .205 | .403 | .496 | .066 | .045 |

The [offline selector](../../results/cf/test_choice.csv) minimizes expected severity minus 0.085 times predicted progress over the six recorded options. The deployed command filter has additional terms. Direct fall ECE is .021 and first-contact ECE .012. These averages conceal action-selection errors. See [calibration and ranking](../../results/cf/test_risk.csv) for each seed.

M1 improved concordance over conventional training by 7.19 percentage points [1.82, 13.17] at equal window count. Against unranked supervision the difference was +6.09 [−0.31, 11.70]. A descriptive allocation check preserves the observed selection frequencies conditional on the sixth option, then assigns actions independently of state. Compared with this marginal policy, M1 changed failure by +0.11 points [−0.69, 0.95] and progress by +0.015 m [0.007, 0.024]. The null uses evaluation frequencies and the interval holds those frequencies fixed. It is an offline diagnostic.

![Ordering by resource constraint](../../results/cf/ranking.png)

### 5.2 Does ordering transfer into control?

The primary comparison found **287/360** direct successes versus **290/360** conventional, with 43 falls and eight contacts each. The paired fall difference was 0.00 points [−3.06, 2.78]. Effective progress changed by +0.025 m [−0.073, 0.125]. The success criterion was not met. Relative to the identical unranked architecture, direct success changed by −1.11 points [−3.89, 1.39]. The recurrent model scored 284/360. The hybrid matched conventional success, with two fewer falls and two more contacts.

The [full table](../../README_V3.md) includes all 13 methods. On the mixed course, M1 achieved 5/60 and fell 42 times. V2-R achieved 8/20 and fell ten times. On slip, M1 achieved 42/60 versus 45/60 conventional. On ID, mass, weak and noisy, both achieved 60/60 each. These ceiling effects reduce power. The direct filter changed Depth's command by more than 0.02 on 5.7% of decisions averaged per episode. Its predicted fall risk exceeded or equaled 0.20 at least 300 ms before 32/43 actual falls, compared with 38/43 for conventional training. Lead is measured to the end of the incident tick with a six-tick lookback. The observed response to a warning includes subsequent replanning.

![Empirical progress and fall frontier](../../results/cf/frontier.png)

### 5.3 Budget and planner sensitivity

The pilot-sized model, one random branch per anchor, uniform half and focused half scored .415, .409, .443 and .414 in concordance. These conditions differ in distinct states and updates. The 30,000-window study used 172,688 valid branch transitions before prefix costs, compared with 100,052 original V2 transitions reused in overlapping windows. Including settling, prefixes and restoration checks, the [budget experiment](../../results/cf/budget.json) matches 107,474 versus 107,812 simulation ticks and 15,456 labeled windows per arm. Direct concordance fell to .490 versus .591 conventional, a difference of −10.15 points [−18.66, −1.15]. The contrast changes the number of distinct source trajectories. It cannot identify a universal sample threshold.

A [fresh 720-trial control check](../../results/cf/cost_paired.csv) yielded 276/360 versus 275/360 successes, a difference of +0.28 points [−2.22, 2.78]. Falls were 37 versus 39 and contacts 13 versus nine. Effective progress was 3.551 versus 3.553 m. The apparent ordering advantage did not survive physical cost matching.

In a separate [440-trial follow-up](../../results/cf/inside_paired.csv), the stronger Guard planner used its own motion model and CEM. We replaced the risk score for the first six ticks, removed the steering lock, and selected risk scale 1.0 using 36 separate validation trials. On fresh mixed and weak courses, direct supervision yielded 72/120 goals versus 70/120 conventional, a difference of +1.67 points [−3.33, 6.67]. It produced five fewer falls but five more contacts. Guard alone scored 23/40 and V2-R scored 25/40. This experiment also exposes predictors trained on constant plans to changing CEM sequences.

![Paired control estimates](../../results/cf/paired.png)

### 5.4 Zero-shot transfer

A [second CTS checkpoint](../../results/cf/transfer_summary.csv) received the same internal interface without fine-tuning. On weak, slip and mixed, hybrid scored 11/36 versus conventional 12/36 and Guard 21/36. The hybrid minus conventional interval spans −11.11 to +5.56 points. One fixed fit was transferred.

We first ran the [upstream Go2 wave task](../../results/cf/upstream_wave3.yaml) at level 3, seed 42, obtaining success and quality 0.7579. Then we ran 72 [RoboGauge Single trials](../../results/cf/gauge_runs.csv) on wave, ascending stairs and obstacles, two levels, three paired seed/physics settings and two checkpoint families. We kept official goal updates, noise, delay, scoring, timeouts and penetration handling. The proprioception-only speed adapter used fit 131, with no external optimization.

| RoboGauge subset | Original goals | Filter goals | Original quality | Filter quality | Linear tracking score, original → filter |
|---|---:|---:|---:|---:|---:|
| CTS | 15/18 | 15/18 | .5570 | .5431 | .6619 → .6552 |
| MoE | 17/18 | 16/18 | .6158 | .6166 | .7008 → .6960 |

The filter changed 1,785 of 22,846 logged policy calls outside settling. Four runs in each arm returned penetration warnings. The [paired tables](../../results/cf/gauge_paired.csv) preserve all scores and resample six terrain-level blocks, treating the three randomization settings as fixed. The sample is small. This is neither a full Stress score nor a replication of the RSS paper's complete evaluation. No external gain was established.

## 6. Discussion

A pairwise loss can improve discrimination on rare discordant choices even when its top-ranked action is unsafe. Only one in ten held-out states provided evidence about ordering. The finite oracle still failed on 102 states, while the actual selector failed more frequently than the nominal command. State-dependent allocation improved short-term progress at similar incident rates. The restrictive command bank and short time available to recover plausibly contribute, but replacing the planner did not establish an advantage. The external results give further reasons to avoid transferring safety claims from offline metrics.

The observed non-dominated methods for fall rate and effective progress were B3 and V2-R. Constant slowing reached zero goals. A future experiment should sample earlier, repeatedly restore interesting decisions, collect changing sequences from the planner's own proposal distribution, and preserve a fixed simulator budget across arms. A distinct terrain generator and larger number of independently trained models would improve uncertainty estimates.

## 7. Limitations and resources

The 0.6 s horizon, synthetic shifts, ideal odometry, coarse depth, short routes and one low-level training policy limit interpretation. High-risk source selection uses hindsight. Calibration uses branched validation even for conventional fitting. Windows within a source are correlated. The oracle is local. Neither intervention probabilities nor disagreement certify safety. Multiple secondary intervals are unadjusted. The code evaluates simulated Go2 models only.

All work ran on an [i5-10300H and 4 GiB GTX 1650](../../results/hardware.txt) with PyTorch 2.5.1+cu121, driver 535.309.01 and FP32. The external evaluator used its own MuJoCo 3.2.3 dependencies with the local PyTorch build. Four workers expanded and audited the data in 462.3 s after the pilot. M1 has 127,598 parameters and M2 has 144,542. Median throughput across full M1 training epochs was 56,108 windows/s. The [GPU trace](../../results/cf/gpu.csv) sampled every 500 ms through the main training sweep including data loading, averaging 16.8% device utilization with a peak of 531 MiB total usage. Peak PyTorch allocation across the fits was 225.5 MiB. These compact predictors left GPU capacity unused.

Primary baseline and learned trials took 420.0 and 421.5 s wall time, respectively, with overlapping jobs. M1 decision latency including depth was 12.75 ms p95. B4 and V2-R exceeded 100 ms on three and one calls respectively. Absolute torque-displacement work is a 50 Hz mechanical proxy. Computation, seeds and individual outcome tables are available in the [evidence directory](../../results/cf/).
