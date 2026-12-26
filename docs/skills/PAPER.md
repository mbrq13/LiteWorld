# Learning When and How to Recover

## Predictive Recovery Skill Learning for Robust Quadrupedal Locomotion

*LiteWorld working paper · MuJoCo simulation · December 2026*

## Abstract

We investigate whether a frozen quadrupedal locomotion controller can recover more often by selecting short feedback maneuvers before support loss. A physical audit of 123 historical incident windows distinguished earlier barrier contacts, clearance failures and sustained returns to supported motion. A first search failed a prespecified feasibility gate. A separate library of released maneuvers passed on 5 of 24 new incidents at one second of lead. We trained a compact option policy by imitation on a matched bank of restored simulator states, comparing three offline initialization curricula and four supervisors. Only 25 of 960 training states supported a transition from nominal violation to sustained recovery within the library. In 80 new paired courses with three training seeds, the recoverability curriculum achieved 32.1% success versus 32.5% for Guard and 37.5% for V2-R. Replaying 2,304 held-out branches with the deployment planner preserved 29.5% of optimal action labels. The intervention also activated on every unperturbed course. We find no closed-loop improvement.

## 1. Introduction

Better forecasts have repeatedly failed to yield better decisions in this simulator. V2 risk and visual planners had identical nominal success and fall counts in their original comparison. In [V3](../cf/PAPER.md), direct counterfactual risk changed success by −0.83 percentage points relative to conventional fitting (95% paired interval −2.50 to +0.83). Matching physics cost reversed an offline ranking advantage. [V4](../recovery/PAPER.md) found 164 discordant decisions under active acquisition versus 62 under uniform sampling. Active success was 28.3% compared with 38.3% for V2-R. A joint extension residual increased contacts without increasing goals.

This study separates three questions. Does an admissible action still permit a supported return? Can a student identify the useful action? Can it trigger early enough without unnecessary corrections? The experimental unit for deployment is the matched course. Training questions use stored counterfactual outcomes from separate sources.

## 2. Related work

[Fall prediction, control and recovery](https://doi.org/10.1016/j.isatra.2024.05.039) separates prediction from managing impact and recovery. [Quadruped capturability](https://arxiv.org/abs/2201.11928) connects support phases with viable states. [Hierarchical recovery](https://arxiv.org/abs/1901.07517), [Safe RL](https://arxiv.org/abs/2203.02638) and [Recovery RL](https://arxiv.org/abs/2010.15920) motivate explicit behavior selection. [Deep Compliant Control](https://crl.ethz.ch/papers/hartmann2024deep.pdf) motivates relaxing tracking after disturbance. [Predictive Safety Curricula](https://arxiv.org/abs/2609.37070) motivates a comparison against incident-enriched initialization. The [critical review](RESEARCH.md) contrasts related recovery, residual, adaptation, planning and benchmark approaches. Our contribution under test is a matched measurement protocol and an option-selection hypothesis. We make no priority claim.

## 3. Method

### 3.1 Physical audit

The legacy fall detector triggers below 0.145 m downward clearance or 0.55 trunk vertical component. We preserve its original truncation and separately continue to observe contact and posture. We require five supported ticks with height at least 0.225 m, vertical component at least 0.90, horizontal angular speed at most 3 rad/s, foot support in at least 30% of each tick and no non-foot or barrier contact. Net advance between first and fifth sample must be at least 0.10 m. A sustained endpoint must satisfy this rule in the final five ticks.

In 67 windows, prior barrier contact had already invalidated task success. Another 23 first incidents were barrier contacts. All 33 remaining windows crossed the clearance threshold. Only five of these 33 contained a supported return in the next 1.5 seconds, despite 26 ending above the height threshold. Twenty-one had a limb contact at the incident and 20 exceeded a joint range at the sampled instant. Mean foot occupancy was 99%, but mean sampled slip was 0.95 m/s. These observations explain why a height rebound is an incomplete recovery label. See the [full instrumentation audit](PHYSICS.md) and [historical playbacks](../../results/skills/history.mp4).

### 3.2 Physical decision gates

Starting with a straight reference on fresh support, traction and mixed scenes, we restore MuJoCo integration state, actuator memory, previous action and scheduled disturbances. We test lead times before the first incident tick ends, which gives the diagnostic selector privileged timing. A local save requires no barrier, trunk contact or legacy fall through 0.6 s beyond the incident, a sustained endpoint and at least 40% of the commanded advance over the full branch.

The [first library](GATE.md) includes four constant offsets and two analytical responses. Catch follows lateral drift with roll-rate and yaw feedback. Damping opposes drift and reduces speed. Joint probes start at zero and slew by at most 0.025 rad per 20 ms toward a height-dependent extension or flexion, with a maximum 0.12 rad calf bias and half opposing thigh bias. The incremental target cannot worsen an existing angle-limit exceedance. Above 16 rad/s the requested increment decays. Torque clipping and actuator gain remain in force. These are soft actuator precautions, without a hard joint velocity guarantee. The privileged receding oracle reconsiders five options every 0.3 s using either 0.3 or 0.8 s simulated forecasts. It scores advance, instability, violations and end stability. A three-tick forecast cannot earn a five-tick endpoint bonus, so the horizon contrast also changes access to this term.

At 1 s, constant and analytical commands together found 2/23 saves, below the threshold of three. Joint probes added none. The longer receding selector recovered one traction incident. Avoiding the initial event frequently left an unstable gait. A [second independent gate](PULSE.md) therefore tested releasing corrections after 0.4, 0.7 or 1.0 s with lateral and yaw feedback. It found 0/24, 3/24 and 5/24 saves at 0.1, 0.6 and 1.0 s. The new cases and larger search preclude attributing the difference solely to release. Both libraries give attainable examples. Neither estimates a viability kernel.

**Protocol correction.** The frozen protocol incorrectly states that the retained eight choices cover all five one-second saves. An index-level check of the [pulse records](../../results/skills/pulse.csv) shows that case 1011031 requires the four-tick right maneuver (index 4), absent from the retained bank. The actual subset covers 4/24 at one second, still above the three-case gate. We retained the original protocol, bank, weights and evaluation.

![Independent feasibility samples](../../results/skills/feasibility.png)

### 3.3 Feedback teacher and curriculum

Run Guard to the first barrier, fall or 50 ticks. Select six distinct source times, two early and four around observed instability, pushes or random points. At each time restore the physical state and controller memory. Simulate each of eight options for 16 ticks at identical physics cost. The first command uses Guard. Subsequent teacher steps use the cheaper depth rule with the restored obstacle tracker and fresh 32-pixel depth. Deployment instead recomputes Guard at 10 Hz. This mismatch saves simulation cost and imposes a distribution shift.

Options include hold, braking for four or ten ticks, left or right for seven or ten ticks and seven ticks of lateral catch. After expiry return to the nominal command. Each correction respects the V4 correction radii and absolute bounds. There is no online simulator search. The option-indexed feedback laws are engineered. Learning concerns which skill to use, its duration and activation.

For branch j the target utility is

```text
U = 1.2 save − 1.5 violation + 0.37 min(dx, 1.6)
    − 0.55 posture_cost − 0.002 effort − 0.10 slew
    − 0.15 final_tracking − 0.025 intervention
```

Violation includes a legacy fall, barrier or trunk contact. Save additionally requires a sustained endpoint and displacement above 0.64 times reference speed in meters. The posture cost averages unstable ticks, half-weight limb flags and 0.0003 times sampled peak force capped at 1,000 N. Effort averages absolute mean torque times joint displacement per tick. Slew averages squared command increments. Only the last six ticks penalize velocity error. Whole-course evaluation always scores the external target.

Each arm pays for all six screens, then uses three restored states per source. It retains one random early sample. Uniform chooses two other starts without replacement. Failure prioritizes instability and violations in the next six logged ticks. Viable prioritizes a nominal violation with a sustained alternative, then utility gain over hold. Selection changes which demonstrations enter training. This tests offline curriculum allocation, not the savings of a deployable acquisition policy.

### 3.4 Student and switching

The input consists of three 48-channel sensor and command samples, target, current Guard command and the tracked obstacle segment. Training-only normalization precedes a 96/48-unit MLP with SiLU and first-layer normalization. Each option predicts utility, violation and save logits and a classification logit. The value objective combines smooth L1 utility error and half-weight binary cross entropy for the two events. The imitation variant adds cross entropy on the maximum-utility index. The two variants select by utility or class logit respectively. The nominal hazard is logistic-calibrated on validation.

The [pilot](../../results/skills/pilot_choice.json) compared three fits on 32 sources. Imitation yielded −0.0286 validation utility versus −0.0528 with the value selector, −0.1089 random and +0.0518 for continuing. The stated scale criterion permitted improvement over random. Imitation advanced despite worse utility than hold. This motivates testing abstention and precludes interpreting the pilot as control success.

The predictive switch uses estimated utility gain plus 0.25 times the increase in predicted save probability over hold. The [alternative triggers](CONTROL.md) use calibrated nominal risk, clearance alone or a physical rule. All learned selectors can choose hold. Each maneuver runs to expiry followed by a three-tick lockout. This is temporal hysteresis. The rule does not measure the true time left before failure.

## 4. Experimental setup

The [predefined protocol](PROTOCOL.md) allocates 160 training, 32 validation and 48 independent option-test sources. The 32-source pilot is nested. Use 40 AdamW epochs at 0.002 with 48 examples per batch, a common epoch permutation per fit and selection by validation loss. Optimization seeds are 131, 317 and 719. All full arms have 480 starts, 400 updates per fit and an acquisition charge of 6,484,700 physics steps. The 960 screened states included 347 unsafe nominal branches and 25 with a sustained rescue option. Validation is reused for pilot comparison, checkpoint selection, calibration and choosing a gain threshold.

At evaluation the same CTS150 gait receives velocity commands at 10 Hz and runs at 50 Hz over 500 Hz MuJoCo. We compare 80 new matched scenes across unperturbed ID, support, shifted traction and mixed terrain. The latter two lower friction by 18%, add 0.5 kg, scale motor gain by 0.96 and change event times. Lateral pulses last 100 ms with balanced signs and magnitudes of 110 or 190 N. Each sign-magnitude cell has only five seed clusters. ID has no push. Control rollouts preserve original goal and fall scoring. A separate run with CTS100 probes zero-shot transfer. There is no hardware deployment.

The primary success criterion requires strictly positive paired lower 95% confidence bounds against both Guard and V2-R, no higher historical fall or complementary trunk contact fraction, and at least 95% of each comparator's mean effective progress. We average fits and course families within seed, then resample 20 paired scene seeds 10,000 times. Fit dispersion is separate. Single-fit supervisor and earlier overlay contrasts use matching fit 131. Secondary intervals are descriptive and unadjusted.

## 5. Results

### 5.1 Which decisions do the students learn?

The [validation gains](../../results/skills/selection.json) selected 0.15 as the trigger, with mean utility +0.0361 compared to +0.0228 at 0.05 and +0.0191 at 0.30. Even this best variant fell short of +0.0518 for hold. We proceeded to the prespecified evaluation without changing the switch.

The [independent option test](../../results/skills/predict.csv) includes 288 starts from 48 sources. Nominal violation prevalence is 107/288. Columns below give the number of selected train states that actually admit a sustained rescue and the mean of three test estimates. Agreement is exact top-option agreement with the hindsight utility maximum, before the switch. Average precision, Brier score and expected calibration error concern nominal violation over 1.6 s.

| Curriculum | Sources | Train rescues | Agreement | Greedy utility | AP | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Uniform | 32 | 0 | .370 | −.072 | .578 | .207 | .070 |
| Failure | 32 | 2 | .392 | −.048 | .626 | .199 | .046 |
| Recoverability | 32 | 4 | .358 | −.097 | .604 | .201 | .051 |
| Uniform | 160 | 5 | .374 | −.085 | .662 | .192 | .077 |
| Failure | 160 | 13 | .404 | −.026 | .750 | .172 | .070 |
| Recoverability | 160 | 25 | .325 | −.088 | .708 | .178 | .079 |

The larger budget improved nominal risk discrimination across curricula. It reduced action agreement for the recoverability arm despite five times as many useful examples as uniform. The small and large experiments use 80 and 400 updates respectively. This measures combined data and optimization scaling. Hold attained −0.0355 test utility and the hindsight maximum attained +0.4543. These are branch returns under the teacher continuation.

The [decision audit](../../results/skills/choices.csv) isolates seven starts where hold violates and an action can restore supported motion. Under the predictive switch, the recoverability students acted on 6, 3 and 3 of these seven, respectively. **All attempted rescues failed.** Removing the trigger increased attempts to 6, 4 and 6 without obtaining a save. Under predictive activation the students also introduced 11, 13 and 12 violations on 181 safe starts. The failure-focused students obtained 1, 0 and 1 saves with 3, 1 and 2 adverse outcomes, respectively. The denominator is seven shared opportunities, with correlated decisions across fits. It is too small to infer a general ordering of recovery ability.

### 5.2 Does the demonstration label survive replanning?

After model selection we repeated all 2,304 test branches with the actual Guard controller and 80-pixel sensor throughout the continuation. We reconstructed every prefix and checked exact equality of the integration state, actor memory, previous action and policy input. Each sibling receives its own copy of the tracker, gait history, planner warm start and random generator. The student can intervene once. This diagnostic changes both the continuation and its depth resolution. It was added after inspecting poor option transfer. It does not enter the primary test or training.

| Continuation | Violating holds | Rescuable starts | Hold utility | Oracle utility | Best-option agreement with teacher |
|---|---:|---:|---:|---:|---:|
| Training guide | 107 | 7 | −.035 | .454 | 100% |
| Guard | 110 | 3 | −.074 | .320 | 29.5% |

Only one rescue opportunity was shared. Of 2,304 paired options, 372 changed violation status and 187 changed sustained-save status. Applying the guide's hindsight maximizer under Guard lost .379 utility relative to Guard's local optimum. This consumed most of the available .394 oracle advantage over doing nothing. Exact agreement can penalize nearly equivalent actions. The utility and event changes show that some differences were consequential.

All three recoverability students rescued two of the three Guard opportunities and introduced 12, 16 and 14 violations, respectively, across 178 safe holds. Their mean changes in utility were −.035, −.058 and −.043. Uniform and failure students rescued none of the three. This small conditional signal does not establish better recovery. It demonstrates the sensitivity of the intervention target to the deployment controller. See [paired branches](../../results/skills/alignment.csv), [label changes](../../results/skills/shift.csv) and [source-cluster estimates](../../results/skills/option_effects.csv).

### 5.3 Primary closed-loop test

We evaluated 1,440 trajectories. The three curricula reuse 80 scenes across three training seeds. Every other row uses one controller and the same 80 scenes. The collision column is the historical barrier event through termination. Trunk contact and finishing with sustained motion use complementary continuations. These events can overlap. Progress is capped at 4.1 m and set to zero after a historical fall or collision.

| Controller | Goals | Success | Fall | Collision | Trunk | Stable finish | Progress m |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 22/80 | 27.5% | 57.5% | 11.3% | 65.0% | 32.5% | 1.448 |
| Guard | 26/80 | 32.5% | 66.3% | 3.8% | 67.5% | 28.8% | 1.333 |
| V2-R | 30/80 | 37.5% | 60.0% | 0.0% | 62.5% | 28.8% | 1.640 |
| V3 direct | 27/80 | 33.8% | 62.5% | 1.3% | 61.3% | 26.3% | 1.538 |
| V4 active | 24/80 | 30.0% | 67.5% | 1.3% | 65.0% | 27.5% | 1.333 |
| Fixed brake or catch | 30/80 | 37.5% | 62.5% | 2.5% | 62.5% | 25.0% | 1.538 |
| Uniform | 74/240 | 30.8% | 67.5% | 0.8% | 67.1% | 26.7% | 1.328 |
| Failure | 77/240 | 32.1% | 65.8% | 1.7% | 66.3% | 25.8% | 1.348 |
| Recoverability | 77/240 | 32.1% | 65.8% | 1.7% | 69.2% | 25.4% | 1.362 |

**The primary criterion failed.** Recoverability minus Guard success was −0.42 percentage points (95% interval −6.25 to +6.25). Against V2-R it was −5.42 points (−12.50 to +0.42). Across repeated fit-scene pairs, 13 goals gained relative to Guard were offset by 14 losses. Against V2-R there were four gains and 17 losses. Fall-rate differences were −0.42 points (−7.08 to +5.83) and +5.83 (−1.25 to +13.75). Trunk contact increased by 6.67 points relative to V2-R (+0.83 to +12.92, exploratory). The student preserved only 83.1% of V2-R effective progress. The apparent advantage over the unmodified gait comes with more falls.

Fit-level sample standard deviations for success were 1.44, 1.91 and 0.72 percentage points for uniform, failure and recoverability, respectively. The recoverability gain over uniform was +1.25 points (−1.67 to +5.00), and over failure it was zero (−3.75 to +4.17). A similar overall mean can mask different individual successes.

![Paired effects](../../results/skills/effects.png)

### 5.4 Activation, physical recovery and cost

Using only fit 131, the same option student achieved 33.75% success with the height rule, 35% with physical signals, 31.25% with risk and 32.5% with predicted opportunity. All three paired switch contrasts include zero. Fixed feedback with the physical trigger reached 37.5%. The predictive student intervened on all 60 unperturbed fit-scene pairs, occupying 60.2% of nominal ticks. The physical and height switches never activated on those 20 courses. Uniform and failure occupied 32.0% and 42.1% of nominal ticks, respectively. These are false-activation proxies. They reveal frequent corrections even where Guard alone achieves all goals.

| System | Supported returns / challenged | Mean return s | RMSE before / during / after | Absolute work proxy J | Saturation | Command slew |
|---|---:|---:|---|---:|---:|---:|
| Guard | 4/59 | 1.28 | .322 / .580 / .427 | 1,183 | 1.95% | .101 |
| V2-R | 9/60 | 1.23 | .310 / .580 / .451 | 1,074 | 1.81% | .111 |
| Fixed | 6/60 | .87 | .332 / .657 / .537 | 1,141 | 2.24% | .141 |
| Recoverability | 10/179 | 1.30 | .358 / .630 / .512 | 1,167 | 2.35% | .140 |

A challenge starts at the first unstable sample at or after a push, even if instability began earlier. Duration runs until the fifth supported sample and is conditional on a return. Recovery can be lost again. Tracking windows cover the pre-impulse interval, the first 0.5 s from impulse onset and the remainder, averaged across all four families including the corresponding time on ID. These complementary errors combine squared planar error with 0.4 times squared yaw error. Strict whole-episode RMSE with zero velocity after termination was .591 for Guard, .545 for V2-R and .614 for recoverability. The work estimate sums absolute joint displacement times mean torque every 20 ms. Slew is the root mean squared increment across the three command channels. Neither quantity estimates electrical consumption.

In nine of 1,440 trials, invalid actuator output or a simulator warning ended telemetry after a strict fall. We retained those failures, assigned zero velocity after censoring, disallowed stable endings and used observed exposure for work, contact, switches and slew. All 480 baseline runs were repeated with explicit censoring checks. Course hashes, success, fall, collision, effective progress and strict tracking matched the initial pass exactly.

### 5.5 Perturbations and transfer

The three key systems succeeded on all ID courses and none of the mixed courses. Guard, V2-R and recoverability reached 10%, 15% and 10% on support and 20%, 35% and 18.3% on shifted traction. [Event timing](../../results/skills/timing.csv) showed that 48/53 Guard, 43/48 V2-R and 137/158 recoverability falls preceded the scheduled impulse. A force-response plot over these difficult courses therefore combines early traction failures with the response to a later push. Force strata also use different seeds.

![Descriptive force strata on the primary benchmark](../../results/skills/forces.png)

The [supplemental impulse diagnostic](IMPULSE.md) crossed 12 fresh seeds with both signs, both force magnitudes and a no-push control on moderate level ground. All 360 runs reached the goal and ended with sustained motion. Only one Guard run met the challenge criterion and recovered. The student occupied 62.0% of ticks without a push and 58.4–61.9% under impulse. At −190 N its tracking RMSE rose from .257 to .352, a paired change of +.095 (+.082 to +.108). The experiment has a ceiling for success and cannot demonstrate a benefit for safety. The [paired estimates](../../results/skills/impulse_paired.csv) retain all results.

In [zero-shot transfer](../../results/skills/transfer_summary.csv) to CTS100, Guard, V2-R and the fit-131 student achieved 13/48, 12/48 and 12/48 goals. All had 35 falls. On the [RoboGauge level 5 subset](EXTERNAL.md), CTS changed from 9/9 to 8/9 goals with mean quality .589 to .558. MoE remained at 9/9 with quality .616 to .617. The adapter lacks both Guard and depth, and uses fixed clearance. Its CTS roll failure was retained. Neither result estimates a complete RoboGauge score.

### 5.6 Resources and reproducibility

All computation was local. The host used an i5-10300H, 15.5 GiB RAM and a 4 GiB GTX 1650 with driver 535.309.01. Python 3.10.12, PyTorch 2.5.1+cu121 and MuJoCo 3.3.7 ran the internal experiments. The benchmark uses [isolated dependencies](../../configs/gauge.lock). The 240-source collection comprised 9,730,400 physics steps with 1,440 anchors and 11,520 branches. Each full 21,200-parameter student saw 480 anchors. The full nine fits totaled 64.4 s including checkpoint overhead, with 50.8 s in optimization for 3,600 batches. Peak PyTorch allocation was 66.1 MiB. The [device trace](../../results/skills/gpu.csv) recorded 7.2% mean and 22% peak utilization, 241 MiB peak device usage and 60 °C maximum during the training invocation. The compact supervised fits were too small to saturate this GPU. The experiment was dominated by CPU simulation and planning.

The [CPU microbenchmark](../../results/skills/profile.json) recorded 6,687 simulation steps/s including the gait and contact instrumentation. Warm student-only p50/p95 were 0.57/0.87 ms. In deployment trials mean within-episode p50/p95 including depth, Guard and the supervisor were 26.8/41.2 ms for the recoverability curriculum. Three of its 240 p95 values exceeded 100 ms under concurrent load. Schedules differed across jobs, so these latencies cannot rank implementations or certify real-time behavior. [Compute log](STATUS.md) and [reproduction instructions](REPRODUCE.md) describe resumable stages. [Repeat fits](../../results/skills/repeat.csv) reproduced all 21 selected state dictionaries and calibration parameters exactly on this host.

## 6. Discussion

The experiment identifies two separable obstacles. First, physical opportunity is rare under the available command interface and the sustained endpoint definition. A library that can prevent the first contact may still leave an unstable robot. Second, a counterfactual label describes an action **and its continuation**. Even with identical initial measurements and identical first commands, replacing a cheap continuation changed which states offered a rescue. The small number of useful decisions made a favorable rescue count particularly vulnerable to errors on safe states.

The learned gate uses estimated relative benefit. Validation utility remained below hold, and the gate fired often even on easy ground. A plausible mechanism is that selecting for large hindsight gains biases the distribution of perceived opportunity. The observed activation difference supports investigating this account. The study cannot separate selection bias from approximation error or closed-loop covariate shift. A clean follow-up would label training branches with the exact deployment planner, and prospectively require a lower bound on advantage over hold on natural-frequency validation data before closed-loop scaling. It would need fresh evaluation seeds.

## 7. Limitations and conclusion

- All experiments concern simulated locomotion on one morphology with idealized odometry. No result establishes hardware reliability, formal safety or a viability kernel.
- The joint probes cover two simple reflexes. Their null result did not justify residual PPO here. It cannot exclude a stronger low-level controller. The student chooses feedback primitives and durations. It does not learn torques, self-righting or contact sequences.
- The first gate failed and the second is exploratory. The first search and pulse test have different samples. Training chose the better of two pilot objectives using the same validation pool later used for calibration. The temporal switch ablations and transfers have one fit. The statistical intervals condition on the fitted models.
- Incidents overlap within original trajectories. Height is a downward ray and support is a contact occupancy proxy. Saturation, work and impact are approximations. Recovery times condition on successful returns. A severe primary suite and a ceiling in the supplementary push study limit causal claims about impulse response.
- The continuation audit and crossed impulses are post-selection diagnostics. Their outcomes were excluded from training. The timing of a future incident is unavailable in the deployed policy.

We found no evidence for replacing Guard or V2-R with this learned supervisor. The reproducible finding is narrower. A recovery curriculum can enrich scarce physical alternatives while leaving the chosen interventions harmful under a different continuation. Measuring that mismatch and unnecessary activation is essential before crediting an improvement in risk prediction with improved control.
