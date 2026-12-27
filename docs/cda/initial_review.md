# Initial independent review of LiteWorld

**Verdict at `8082ab1ee7ccb2d1de3faa64b468d3f60b3e8334` · 27 December 2026.** The archived selective
correction improved terminal tracking success on CTS100 in the scheduled simulator. The prespecified
joint test failed. Evidence for a benefit on MoE-CTS137, superiority to action-conditioned risk, a
causal role for controller identity, and transfer to a new controller is insufficient. A useful next
test would ask whether knowing how the deployed controller responds changes *which correction helps*
on a shared physical history, and whether that information improves fresh closed-loop outcomes at
comparable intervention cost.

This is a retrospective audit of the frozen releases and a prospective critique for a follow-up. I
saw historical outcomes. I did no model fitting, threshold search, controller selection, new
simulation or modification of historical data. I have not reviewed an integrated follow-up
implementation or its results. Recommendations below are review criteria, separate from the
historical [protocol](../cc/PROTOCOL.md).

## What the archive supports

I checked the [replay digest](../../results/cc/replay.sha256) and read the compressed branch tables
in memory. For every one of 36 logged rules including seed variants, I joined the
[ID](../../results/cc/id_choices.json), [faster](../../results/cc/ood_choices.json) and
[sham](../../results/cc/sham_choices.json) choices to the [archive](../../results/cc/replay.zip).
For each triple `(a,b,j)`, row `j` at probe two matched the first key, controller, family and
roll-in action `a`. Its no-op vector equaled the first table's outcome for `a` in all eight fields,
exactly. No action was taken after recorded failure. I scored column `b` against the original
first-table no-op. This checks consistency of stored outcomes, without rerunning TorchScript,
fitting or MuJoCo.

The keyed preflight, calibration, validation, two training halves, selection, margin, ID, faster and
sham sets had respectively 32, 96, 288, 480, 480, 192, 576, 576, 288 and 160 distinct keys with no
cross-set overlap. The expansion reuses calibration by design. The keyless acquisition prefixes
require a separate [order and manifest check](../cc/FIT_AUDIT.md). The deployment freeze at
`2d885b7` precedes the recorded ID, faster and sham decisions in Git. This evidence cannot certify
who saw which data outside the repository.

For the paired intervals below I averaged within key over the three fits and applicable controllers,
then resampled sorted keys within each family 10,000 times with NumPy seed 9401, equally weighting
families as [specified](../cc/STATS.md). Intervals condition on the chosen severities, fitted
weights and these controllers. They exclude variability from recollection, retraining or sampling
controllers.

| Reconstructed contrast | Change in sustained success, percentage points | Interpretation |
|---|---:|---|
| Selective static GRU vs frozen, ID | +5.18 [3.94, 6.39] | 77.34% to 82.52%. Survival alone rose 1.77 [0.81, 2.75] points. |
| CTS100, ID | +10.65 | 221 saves and 37 losses over 1,728 repeated outcomes. |
| MoE-CTS137, ID | −0.29 | Six saves and 11 losses over 1,728. The [interval](../../results/cc/summary.csv) includes zero. |
| Selective vs frozen, faster | +4.46 [3.41, 5.44] | CTS +8.91, MoE 0.00. Only requested speed shifted. |
| Selective vs candidate risk, ID | −0.61 [−1.82, 0.58] | Inconclusive for superiority or equivalence. |
| Selective vs candidate risk, faster | −2.84 [−4.40, −1.27] | Risk achieved 73.78% versus 70.95%. |

The [joint decision](../../results/cc/decision.json) required at least +5 points pooled, a positive
lower bound, nonnegative means for **both** controllers and both sham checks. MoE failed the mean
criterion. The pooled lower bound also falls below five, so a population effect of at least five
points is unestablished. Zero harms on 160 independent sham keys gives the exact one-sided 95% upper
bound `1 − 0.05^(1/160) = 1.855%`. Added error was zero and the selector abstained on all 1,920
probes. Counting probes as independent trials would overstate precision.

**Concentration matters.** Of 179 net ID successes across repeated fits, 134 came from CTS
motor-gain loss and 38 from CTS payload. The other ten controller-by-family cells contributed seven
combined. At higher speed CTS motor loss contributed 82 against 77 net overall. These are additive
counts under the locked mixture, with no change of weights. Friction and support contributed zero
net in both tests. A pooled average cannot establish broad recovery across disturbances.

**Opportunity is distinct from selection.** On 576 validation controller trials, I counted 446
nominal successes, 505 achievable by command, 511 by joint actions, 505 by feedback, 472 by
switching, and 528 by the eligible union, each allowing no-op. Switching added only 26/576 and
missed the five-point screen. A success dominates any unsuccessful utility here and hindsight can
always abstain. The positive utility screen therefore supplies little independent evidence of
learnability. On ID, MoE had 48 distinct first-probe opportunities with nominal failure and some
successful action. The selector saved four of 144 repeated opportunities at that probe. Its six
end-to-end saves use a different endpoint comparison. The [attrition
analysis](../../results/cc/attrition.csv) is exploratory and depends on filter order. A blocked
positive score need not have selected a successful action.

### Earlier releases as checks on interpretation

I recounted the episode rows below and checked the linked supplementary tables. The studies change
controllers, sensors, tasks, horizons and scoring. Their percentages cannot form a performance
trend.

| Record | Archived observation | Threat to an inference |
|---|---|---|
| [V1 tracking](../../results/final_episodes.csv) | On 30 ID trials B2 and B3 averaged 0.1666 and 0.1568 with zero falls. | Better tracking leaves recovery from a fall untested. |
| [V2 courses](../../results/v2/final_episodes.csv) | V2-V and V2-R each finished 101/120 with 17 falls. Guard finished 103/120. | The gain against historical B3 cannot identify a benefit from adding the learned risk penalty. |
| [V3 branches](../../results/cf/learned_episodes.csv) | Direct 287/360, ordinary 290/360, both 43 falls. [Budget matching](../cf/BUDGET.md) changes the ranking comparison. | More labels per start change coverage and simulation cost. Equal windows alone do not isolate branching. |
| [V4 acquisition](../../results/recovery/allocation.csv) | Active found 164 mixed states versus 138 for event focus, yet only 65 versus 69 nominal rescues. [Closed loop](../../results/recovery/control.csv) gave 51 versus 52 goals in 180 attempts. | A mixed set of actions can consist of ways to damage a successful baseline. |
| [V5 feedback](../../results/skills/skills.csv) | The recoverability curriculum finished 77/240. In the [timing subset](../../results/skills/timing.csv), 137 of 158 falls preceded the push. All 360 [crossed trials](../../results/skills/impulse.csv), including zero force, succeeded. | One task confounds route failure with recovery, the other has a ceiling. The [continuation swap](../../results/skills/shift.csv) agreed on the best choice at 85/288 starts. This comparison alone cannot distinguish a meaningful reversal from a near-tie or establish transfer to a new gait. |

## What would identify a controller effect?

**Cross the continuation at a fixed prefix.** A common random key pairs external draws. By tick 85
the two gaits have already changed contacts, body state and memory. For a prefix generated by
controller `p`, keep checkpoint `s`, executed history, disturbance and scoring window fixed. Execute
each maneuver under the same specified executor. At release, compare continuations `c` and `d` from
copies of that action's release state. Do this for no-op too. In a no-op branch the controller
change must occur at the same boundary. Score

```text
A_c(s,a) = G(s,a,c) − G(s,0,c)
I(s,a)   = A_c(s,a) − A_d(s,a)
```

An additive action-independent effect of a stronger tail cancels. If the executor changes too, label
the result a joint executor-and-tail contrast. Cross both prefix directions, report switch-only
costs and native-policy results separately, and include both positive and negative transfers. Report
margin-separated rank reversals and regret from using the other tail's preferred action, including
ties and no-op. A nonzero interaction need not change the optimum. A lower utility for a mismatched
choice can also arise from estimation error. Use exact paired simulator labels to measure
dependence, then a separate held-out comparison of matched, deliberately mismatched and
controller-blind predictors with identical data and decision rules to measure learnability.

**Respect time and memory.** Clone integration state, contact warm start, parameters, clock, pending
forces, executed residuals and score accumulators. Preserve branch-specific observations through
release. For a different recurrent controller, reconstruct its native memory from the actually
executed prefix under an explicit shadow-update convention. Check observation order, scale, command
history, joint ordering and previous executed action against native inference. A copied five-frame
CTS buffer cannot by itself initialize a six-frame newest-first export. Verify same-controller
identity, uninterrupted no-op, reversed branch order and repeatability before interpreting a switch.
At tick 105, four frames still reflect the first maneuver and a sustained force can still be active.
The exact identity

```text
G(a,b) − G(0,0) = [G(a,0) − G(0,0)] + [G(a,b) − G(a,0)]
```

requires the second decision's own history. The first label assumes no further intervention. Greedy
hindsight does not bound the best joint action pair. Do not infer a closed-loop gain from
second-probe rankings conditional on reaching different states, or from swapping a first choice
while reusing the original second history.

**Protect the information boundary.** The [archived selector](../../src/liteworld/cc/study.py)
receives a table containing futures for the oracle. Its learned paths score history and controller
code, with an external simulator fall mask. For new work, separate inference inputs from labels and
check that permuting or removing future and metadata columns leaves learned choices unchanged.
Exclude scenario ID, family, severity, exact event clock, hidden force, simulator state, future
actions, release state and any outcome-derived action mask. A controller fingerprint computed by
querying a frozen actor on predeclared inputs can be causal at deployment. Query a clone, verify no
change to the live actor, count the calls and give the control arms equivalent access. A descriptor
computed from future physical responses is privileged. Scheduled probes give timing information even
without an explicit clock.

Group all siblings, controller permutations, levels, probes and derived labels by original scenario
**before** partitioning. Keep historical tests archival. Use fresh namespaces and immutable hashes
for splits, actor versions, physics, ordered actions, fit inputs, calibrations and final deployment.
Fit preprocessing on eligible training rows only in a new protocol. I reproduced the [normalization
issue](../cc/FIT_AUDIT.md) in the archive. All ten second histories exceeding 100 in absolute input
were failed MoE impulse rows. The static previous-action standard deviations spanned 181–3,870
versus 0.71–1.86 on reachable rows. This is training contamination from absorbing states, with no
evidence here of test leakage. Its effect on performance remains unknown. Keep failed episodes in
unconditional evaluation.

**Check deployment shift.** The [collection plan](../cc/FITS.md) used an unthresholded pilot to
generate second histories for aggregation. The final conservative rule disagreed on 741, 826 and 808
of 960 prefixes by fit. Margin calibration used nominal histories. The aggregate selective rule lost
4.05 points against static at faster speeds, while their unfiltered versions differed by just 0.06
points. This comparison jointly changes utility and risk fits, histories and margins. Freeze the
first policy before collecting separate calibration histories at the second probe. Report support
and clipping by preceding action and account for the extra simulated steps.

**Distinguish transfer from interpolation.** Explicit ID changed the paired feedforward result by
−0.81 points ID and +0.17 faster. History may reveal the actor even with ID masked. Source-only GRUs
gave −2.49 points transferring CTS to MoE and +2.31 the other way on ID, using unfiltered argmax and
a jointly selected bank and architecture. A strict unseen-controller test must hold the target out
of severity selection, pilot selection, normalization, representation learning, switch labels,
margin calibration and model choice. Record prior target exposure and distinguish zero-label actor
queries, target rollouts and labeled adaptation. Use unseen families where possible and publish each
target separately. Resampling hundreds of scenarios from two related exports does not estimate
uncertainty over a controller population.

## The risk comparison is decisive

The historical [risk network](../../src/liteworld/cc/learn.py) predicts failure of sustained success
for **every action**, including no-op. For binary success and the same information, horizon and
continuation,

```text
E[S(a) − S(0) | H,c] = P(failure | H,c,0) − P(failure | H,c,a).
```

Thus an exact conditional risk difference and expected success advantage have identical population
rankings. The probability of a save alone omits the probability of destroying an existing success. A
paired target could help finite-sample estimation, and utility additionally values survival, error
and intervention count. None of these facts gives paired regression an inherent information
advantage. Comparing against a nominal fall alarm or a fixed trigger misses this control.

The archived selective rule uses **both** a GRU and the static feedforward risk model. Risk alone
uses unrestricted argmin. The [ID comparison](../../results/cc/selective_vs_risk.csv) combines
architecture, objective, filtering and intervention frequency. Selective acted 665/6,867 times
versus 5,169/6,856 for risk. Per episode the difference is −1.30324 interventions. The utility lead
of +0.02482 includes +0.02606 from the locked charge alone. Adding back each policy's own charge on
the same fixed trajectories gives a descriptive difference of **−0.00124 [−0.01597, +0.01333]**.
This accounting check changes no decision or historical endpoint. Risk also acted 1,633/1,920 times
on sham, retained 100% success and used 16.23 J more work per episode. A binary sham check alone
barely constrains unnecessary interventions here.

For a new comparison retain unrestricted candidate risk and a selective version that acts only when
predicted risk reduction clears a development-calibrated margin. Match encoder, action set,
information, roll-ins, labels available, update and calibration budgets, tie rules and decision
opportunities. Include absolute utility and paired utility with the same gate. Separate the effect
of representation by removing or permuting only the controller descriptor while holding the rule
fixed. Freeze rate targets on development keys, report achieved rates and deviations on fresh data,
and never set cutoffs by sorting test predictions. Show saves, losses, success, survival, work,
actions per episode and charged utility together. Use a constant action and a randomized action mix
learned on development data to test whether state dependence adds value. A post hoc frequency match
on a fixed table is a diagnostic only.

## Physical interpretation and a different method

I checked the [simulation implementation](../../src/liteworld/cc/sim.py), [physical
specification](../cc/PHYSICS.md), [amendment](../cc/AMENDMENTS.md) and [trace
subset](../../results/cc/physical_trace.csv).

- The local 500 Hz PD law has inactive XML torque limits. The 48 N·s impulse implies 2,400 N for 20
  ms. Reference ranges were exceeded on 11/16 impulse, 15/16 force and 8/16 payload calibration
  traces. These are inactive model defaults, neither certified ratings nor frequencies for held-out
  interventions. Test sensitivity on fresh paired trials with declared limits applied at a specified
  point relative to motor degradation. Report actual torque, saturation time, speed, mechanical work
  and tracking. A gain multiplier and a torque cap generate different behavior.
- Fifteen kilograms added at trunk COM at unchanged velocity models co-moving mass. A floor step
  changes the clearance reference instantly. Friction changes both foot and floor materials. Check
  effective contact coefficients, mass and inertia after restore, support contact loss and landing,
  and the integrated force direction and duration. Match noise, delay and timestep across arms. A
  post-fall reset is invalid. The amendment retained absorbing failure while making the motors
  passive. Work can fall simply because failure happened sooner.
- Terminal body-frame tracking over 0.5 s permits heading drift and can count trajectories that
  never lost tracking. Report survival, transient error, displacement along the original world
  direction and yaw drift alongside it. Keep the original command when scoring a stop. A delayed
  trigger or continuous detection claim needs new onset and sham exposure tests. The 63 [Stress
  cells](../../results/cc/gauge/stress.csv) per frozen controller average 0.553935 and 0.673432. The
  selected-level term alone accounts for `0.09 × (425 − 342)/63 = 0.11857` of the 0.11950 gap. These
  scores do not measure any intervention policy.

**Alternative hypothesis and experiment.** A robust predictive filter could veto a proposed maneuver
when a bounded adversarial rollout threatens clearance or attitude, then take the least disruptive
feasible fallback. [Nguyen et al., Gameplay Filters](https://arxiv.org/abs/2405.00846) use a learned
adversary and safety strategy with online hypothetical rollouts. This changes the objective from
average labeled return to resisting adverse continuations. It could preserve survival under
disturbance shifts yet sacrifice terminal tracking or miss a narrow decision deadline. A reduced
comparison could propagate a fixed ensemble of plausible forces and motor gains from a causal state
estimate, enforce the same release time and action bank, and select by worst-case constraint slack
with a nominal preference. Lock uncertainty ranges on development data. Charge online simulation and
state estimation, log missed deadlines as executed fallbacks, and compare paired safety, progress
and latency at the same intervention budget. Exact simulator state or the true pending force would
make this a privileged diagnostic. This is a proposed comparison, with no head-to-head result in the
archive.

## Independent prior-work check

I searched for frozen locomotion adapters, counterfactual monitor evaluation, quadruped predictive
filters, policy fingerprints and multi-action targeting. The following overlaps limit a priority
claim. The search was targeted and cannot establish priority.

| Source | Collision and remaining distinction |
|---|---|
| [Li, frozen locomotion adapters](https://arxiv.org/abs/2607.21867) | Same-state Go2 alternatives, fixed controls, frequency-matched allocation and learner refits already separate headroom from deployable improvement. A crossed post-release controller effect would need its own evidence. |
| [Ahmedt-Aristizabal et al., RESCUE](https://arxiv.org/abs/2610.13516) | Restoring simulator and policy state to evaluate actionable alarms and costs already exists in manipulation. A locomotion application alone cannot establish a new counterfactual principle. |
| [Harb et al., Policy Evaluation Networks](https://arxiv.org/abs/2002.11833), [Faccio et al., probing states](https://arxiv.org/abs/2207.01566), [Raileanu et al., PD-VF](https://proceedings.mlr.press/v119/raileanu20a.html) | Action fingerprints and policy- or dynamics-conditioned values have precedents. A transferable estimate of a bounded maneuver's gain under a specified return controller would be a narrower empirical contribution. |
| [Thananjeyan et al., Recovery RL](https://arxiv.org/abs/2010.15920), [Shield-Loco](https://arxiv.org/abs/2606.07193) | Learned recovery zones and post-training predictive filtering precede this work. Shield-Loco searches contact sequences, an interface and online compute budget different from the archived command and joint choices. |
| [Sverdrup et al., multi-arm Qini curves](https://arxiv.org/abs/2306.11979) | Assessing allocation among multiple costly alternatives across budgets is established. Sequential decisions here induce new histories, so a static targeting curve alone cannot validate the deployed policy. |

## Rejection criteria for the next review

These are claim-specific standards. Lock the actual primary contrast, meaningful effect size,
tolerated harm, budget, tail definition, data partitions and multiplicity plan before fresh
outcomes. The archive supplies no independent confirmatory test for a new method.

1. **Reject the paired causal analysis** if no-op replay, action mapping, controller memory, prefix
   equality, exogenous draws or absorbing masks disagree, or if inference consumes unavailable
   information. Quarantine affected blocks. A changed simulator or repaired split needs a versioned
   fresh evaluation.
2. **Withhold the continuation mechanism claim** if only different native trajectories are compared,
   if reversals vanish outside a prespecified tie tolerance, or if a lower paired confidence bound
   for the value of using the correct tail fails to clear the declared minimum. Report controller
   main effects separately. Good prediction of controller identity alone cannot pass.
3. **Withhold practical superiority** unless the primary closed-loop contrast clears its locked
   point and interval rules and all per-controller and sham safeguards. For a replication use the
   original joint rule above, including the one-sided 0.03 m/s error limit. For superiority over
   selective risk require a positive paired lower bound on the claimed endpoint at the declared
   comparable budget. An unmatched budget, fewer actions alone or a utility win wholly explained by
   the charge supports only a trade-off. Do not promote a secondary winner after a miss.
4. **Withhold transfer or physical robustness claims** when target-dependent development, shared
   controller lineage, privileged state, untested actuation limits or narrow speed shifts exceed the
   stated scope. A single held-out export supports a result for that export. Neither a simulated
   pass nor a null result warrants a hardware guarantee or a claim of impossibility.

Keep all scenarios in primary inference, including forced abstentions and early failures. Show
controller-by-family counts, seed variability, reachable denominators and whole-key intervals.
Distinguish failure to demonstrate improvement from evidence of harm. Report a failed gate even if
an exploratory subgroup looks favorable.
