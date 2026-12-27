# Which information changes the first recovery decision?

Development study from `8082ab1`. This is a retrospective diagnostic on CC
training and validation branches. Validation previously screened the action
bank. No new test, release decision, closed-loop estimate or threshold selection
is implied. The script opens only `train1` and `validation` members of the
archive. It also reads six frozen development fits and their calibration record.

## Where the archived rule loses recoveries

There are 288 validation keys, each observed under both controllers. All reach
tick 85. The matched alternatives are the 11 permitted maneuvers plus no-op,
each with the original controller executing the tail to tick 185. No second
intervention is allowed here. The extra validation switch column is excluded.

| Controller | Frozen successes | Frozen failures with a successful alternative | All 12 fail | Maximum gain (pp) |
|---|---:|---:|---:|---:|
| CTS100 | 199 | 60 | 29 | 20.83 |
| MoE-CTS137 | 247 | 22 | 19 | 7.64 |

Of the 60 CTS opportunities, 25 are motor loss, 19 payload, 15 sustained
force and one impulse. **All 22 MoE opportunities are sustained force.**
The 4 cm support drop and friction change have perfect nominal success on
both gaits. When every branch fails, a different time or larger correction
might still work. A success lost on an already successful key counts as one
harm, including in the ceiling families.

Replaying the [archived static GRU and risk filter](../cc/LEARNING.md) at
the same states gives these counts averaged across three fits. Saves, skips
and unsuccessful nonzero choices partition opportunities. Harm has a separate
denominator of nominal successes. The risk cap can change the winning action.
The last step applies the archived utility margins of 0.4, 0.4 and 0.2.

| Gait and rule | Acted | Saved | Skipped | Wrong | Harm | Net pp ± seed SD |
|---|---:|---:|---:|---:|---:|---:|
| CTS raw | 232.7 | 37.7 | 9.7 | 12.7 | 9.3 | 9.84 ± 1.06 |
| CTS filtered | 131.7 | 32.7 | 17.7 | 9.7 | 6.3 | 9.14 ± 0.53 |
| CTS selective | 49.7 | 26.3 | 29.0 | 4.7 | 2.0 | 8.45 ± 1.12 |
| CTS minimum risk | 211.0 | 39.0 | 6.3 | 14.7 | 8.0 | 10.76 ± 0.92 |
| MoE raw | 227.3 | 6.7 | 4.0 | 11.3 | 5.3 | 0.46 ± 0.72 |
| MoE filtered | 122.3 | 5.3 | 12.7 | 4.0 | 3.3 | 0.69 ± 0.69 |
| MoE selective | 3.3 | 0.3 | 21.7 | 0.0 | 0.3 | 0.00 ± 0.00 |
| MoE minimum risk | 213.7 | 5.3 | 3.0 | 13.7 | 7.0 | −0.58 ± 1.06 |

On MoE the raw rule already misses over two thirds of opportunities. Removing
the gates trades additional saves for harms. A pooled margin can be supported
by large CTS effects while leaving the other gait with almost no coverage.
All three selective MoE fits have zero net effect despite some discordant
outcomes. Reporting only a net score would hide this.

## Matched pilot

Train on 480 other keys, 80 per family, with both controllers (960 rows).
Use all 12 labels per row. Inputs are ten causal frames ending at the
decision. For each fit, use training mean and population SD per channel
(floor 0.03), clip standardized inputs to ±6, then mask. Every model has
a 46-input, 48-unit GRU, a 32-unit SiLU hidden layer and 12 candidate
outputs. Within a training set, all cells use the same initialization,
minibatch order and 160 updates per seed (11, 29, 47), AdamW at 0.002
with weight decay 0.004,
gradient norm cap 2, and eight batches of 120 per epoch. No early stopping.
The archived models above used a different training budget and two probes.

- **Sensors** uses the first 33 channels, including commands. Identity
  adds a repeated ±1 policy code. Behavior adds the 12 previously executed
  action channels instead. The fourth condition supplies both. Disabled
  channels are zero. Sensors excludes explicit policy information, although gait can
  still be inferred from motion. The old CC blind model retained actions.
- **Paired** regresses candidate minus no-op success by squared error.
  **Absolute** regresses success by squared error then subtracts predicted
  no-op. These two isolate target construction under the same loss.
  **Risk** minimizes binary cross-entropy of absolute failure and selects
  minimum predicted risk. **Utility** regresses paired CC return including
  survival, tracking and action cost. Direct heads ignore their no-op output.
  Every rule gives no-op exactly zero relative score and takes the first
  maximum without filtering. Intervention frequencies can therefore differ.
- **Motor** adds 0.1 times binary cross-entropy for the training-only indicator
  of the known 50% gain reduction. **Shuffled** uses the same head with labels
  permuted by training key, retaining pairing and prevalence. **Response**
  adds MSE on the 12 changes in scaled joint velocity for each of the nine
  observed transitions. It uses the recurrent state through frame t and the
  executed command stored in frame t+1, excluding the resulting sensors.
  The predictor is causal for that transition. All three share the behavior
  encoder and discard auxiliary heads at decision time. The generic temporal
  control has identical modules with zero auxiliary weight.

## Results

Each cell is mean change from frozen sustained success in percentage points
± sample SD across the three fits. Controllers receive equal weight. The
descriptive 95% percentile intervals below average seeds and controllers
within key and resample 48 keys per family 5,000 times (seed 8082). They
condition on the fits and previously screened bank with no multiplicity
adjustment. The two controllers and three seeds do not create six independent
replicates per key.

| Inputs | Paired success | Absolute success | Absolute risk | Paired utility |
|---|---:|---:|---:|---:|
| Sensors | 4.86 ± 0.30 | 1.50 ± 0.40 | 2.60 ± 0.46 | 5.38 ± 0.30 |
| Sensors + identity | 4.75 ± 0.66 | 1.85 ± 0.56 | 2.60 ± 0.35 | 5.32 ± 0.50 |
| Sensors + behavior | 5.15 ± 0.66 | 2.66 ± 0.36 | 3.30 ± 0.46 | 5.32 ± 0.86 |
| Sensors + both | 5.03 ± 0.46 | 2.84 ± 0.56 | 3.59 ± 0.56 | 5.27 ± 0.27 |

**Target choice has the clearest signal.** With behavior, paired success
minus absolute success is +2.49 pp [0.81, 4.17], paired minus risk is +1.85
[0.12, 3.70], and paired success minus paired utility is −0.17 [−0.93, 0.58].
The two paired targets warrant comparison under a common action budget.
Evidence for behavior beyond sensors is weak at +0.29 [−0.75, 1.33] on
paired success, and behavior versus identity is +0.41 [−0.64, 1.45].
Adding explicit ID to behavior changes paired success by −0.12 [−0.58, 0.35].

| Behavior model | CTS pp | MoE pp | Acted (%) | Mean utility gain |
|---|---:|---:|---:|---:|
| Paired success | 9.72 ± 1.20 | 0.58 ± 0.20 | 86.3 | 0.0506 |
| Absolute success | 5.79 ± 1.45 | −0.46 ± 0.87 | 90.9 | 0.0138 |
| Absolute risk | 6.48 ± 0.87 | 0.12 ± 0.40 | 87.0 | 0.0242 |
| Paired utility | 10.42 ± 1.59 | 0.23 ± 0.40 | 80.4 | 0.0523 |

In seed order, pooled gains for these behavior fits are 4.861, 4.688,
5.903 pp for paired success, 3.125, 2.951, 3.819 pp for risk and 5.903,
4.340, 5.729 pp for paired utility. Sample variances are 0.432, 0.211
and 0.733 pp² respectively. Three seeds give imprecise variance estimates.

On CTS, paired success and risk each save 36 of 60 on average, but harm 8.0
and 17.3 nominal successes respectively. The payload changes are +12.50 and
−4.86 pp. On MoE, paired success saves 6.3, chooses a failing maneuver on
14.3 opportunities, skips 1.3 and harms 4.7. Its MoE utility gain is −0.0050.
Intervening more often alone is unlikely to fix the remaining errors.

### Auxiliary supervision

| Behavior objective and extra target | Pooled pp | CTS pp | MoE pp | Pooled difference vs generic GRU [95% interval] |
|---|---:|---:|---:|---:|
| Paired + motor | 4.63 ± 0.10 | 9.95 | −0.69 | −0.52 [−1.39, 0.41] |
| Paired + shuffled | 4.98 ± 0.72 | 9.84 | 0.12 | −0.17 [−1.04, 0.69] |
| Paired + response | 5.32 ± 0.20 | 10.42 | 0.23 | 0.17 [−0.52, 0.81] |
| Risk + motor | 3.41 ± 1.61 | 6.37 | 0.46 | 0.12 [−0.64, 0.87] |
| Risk + shuffled | 3.13 ± 0.46 | 6.37 | −0.12 | −0.17 [−0.69, 0.35] |
| Risk + response | 3.53 ± 0.40 | 6.13 | 0.93 | 0.23 [−0.12, 0.58] |

Motor-loss validation AUROC ranged from 0.993 to 0.995 for paired fits
and 0.954 to 0.974 for risk. Shuffled fits ranged from 0.341 to 0.571
against real validation labels. True versus shuffled label effects on
recovery are −0.35 [−1.27, 0.58] and +0.29 [−0.41, 1.04] pp respectively.
Response MSE relative to the zero-change predictor was 0.455–0.461 and
0.521–0.551. Accurate auxiliary prediction did not yield a clear decision
advantage. All MoE motor-loss rows already succeed nominally.

### How much transfers across policies?

Each row uses one policy's 480 training rows for 160 updates and applies
the frozen source normalization and selector to the opposite policy.
Both inputs use the same source. No identity channel is active. Source-only
fits see half the unique rows of pooled fits and twice as many epochs.

| Source → validation target | Paired sensors | Paired behavior | Risk sensors | Risk behavior |
|---|---:|---:|---:|---:|
| CTS → MoE | −1.62 ± 1.40 | −0.23 ± 0.20 | −0.69 ± 1.25 | −0.58 ± 0.72 |
| MoE → CTS | −0.12 ± 3.71 | 1.85 ± 4.14 | 1.85 ± 1.57 | −0.81 ± 3.50 |

The paired behavior fits achieve +9.49 ± 0.53 pp on their own CTS
validation rows and +0.69 ± 0.35 on their own MoE rows. Behavior history
alone does not establish reliable transfer. A two-policy ID code has no
defined value for a third controller. These draws also contain one level
per family and only the original command range.

## Limits and next decisions

1. **Match interventions before changing losses.** On the same observed input,
   the population expected paired success gain is the difference of conditional
   mean successes. An accurate failure predictor has the same greedy optimum.
   Shared errors, class imbalance, saturation and the small number of discordant
   labels can make finite fits differ. A utility advantage also changes the
   endpoint. Compare proposals and then separately calibrate a common coverage
   or harm constraint on independent development keys. Keep interventions,
   saves, harms and net utility by gait. A high-coverage raw result cannot
   establish selective performance.
2. **Separate measurable response from mechanism.** Motor classification here
   separates a single uniform loss from five other single disturbances.
   Velocity change under logged actuation is observed, but contacts, payload,
   base acceleration and feedback also affect it. A successful decoder could
   identify the disturbance family or gait. It cannot establish a continuous
   torque scale or response to an untried action. For a stronger identification
   experiment, fork the same state and motor memory, apply a common bounded
   command with randomized gains, and label actual torque or paired short-term
   velocity change. Hold out gain levels, combinations and controllers. Include
   matched excitation, a shuffled-label control and a next-motion baseline.
   Reject a decoder-only success if held-out decisions fail to improve.
3. **Address coverage of states and actions.** Train on force directions and
   phases with opportunities on both controllers. Preserve an equally weighted,
   untouched evaluation mix. Balance *training* keys using training-only
   strata and compare against uniform sampling at equal physics steps. Include
   milder and stronger settings, unannounced timing, sensor delays, shifted
   commands and new frozen policies in prospective tests. For a second decision,
   collect the deployed selector's own histories and branch there. No amount
   of reweighting creates state support after an unseen first action.
4. **Defer continuous residual RL on these logs.** The archive gives complete
   counterfactual feedback for 12 discrete choices and a fixed tail. It lacks
   transitions and rewards under arbitrary joint residuals. A critic can
   overvalue unsupported amplitudes, durations or repeated corrections. First
   measure additional authority with bounded residual primitives branched
   from identical simulator snapshots. If promising, train a residual policy
   in fresh simulation with the frozen base, explicit magnitude, rate and
   duration bounds, resettable memory, action costs and fallback. Charge all
   exploration, roll-ins and tuning against a matched simulation budget.
   Compare against discrete selection and a zero residual at the same decision
   frequency. Evaluate nominal degradation and rare harms independently.

## Reproduce

From the repository root with the pinned environment (Python 3.10, NumPy
1.26.4, PyTorch 2.5.1), no simulator assets or unpacked datasets required.

```bash
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
python scripts/cda_learning.py > /tmp/cda-learning.json
ruff check scripts/cda_learning.py src/liteworld/campaign/learning.py
ruff format --check scripts/cda_learning.py src/liteworld/campaign/learning.py
```

The JSON includes seed values and sample SD, family and controller means,
action and opportunity counts, utility gains, auxiliary diagnostics and
paired contrasts. The script checks development member digests, replay key
alignment and disjointness, historical weight hashes, finite scores, exact
no-op anchoring and the opportunity partition. It does not write checkpoints.
Two local CPU runs reproduced the same 30 model summaries and 17 contrasts
in 200 and 171 seconds. Each run used one compute thread.
