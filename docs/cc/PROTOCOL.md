# Controller-conditioned improvement | prospective plan

Origin 16faa5f. The primary question is whether a brief correction can improve
sustained recovery with *the same pretrained policy executing the tail*.
The earlier barriers and isolated impulses cannot answer it. No new dynamics
model, locomotion training or residual RL in this stage.

## Design frozen before calibration

Use RoboGauge's pinned CTS100 and MoE-CTS137 torque-controlled Go2 on level
ground in local CPU MuJoCo. Check inference against the released exports
and reproduce unaltered RoboGauge scoring separately. Audit other public
families for compatibility. Require at least 90% sustained tracking in
independent unperturbed checks for each primary policy before scaling.
Keep the earlier Guard and V2-R courses as historical controls only.

A trial draws a forward command, phase and perturbation details from a
scenario key shared across policies. Families are impulse, sustained force,
friction transition, added payload, actuator degradation and support loss.
Include no-shift sham episodes. Vary one severity at a time. Screen at least
four severities per family on calibration keys only. Target 50% pooled frozen
sustained success, preferring lower severity on ties, rejecting levels with
over 10% failure before first decision if possible. Report floor/ceiling,
keep even non-discriminative families. Require at least two families with
20–80% success on independent validation and at most 10% pooled early
failure for the recovery benchmark to pass. One calibration-only expansion
of severity bounds is permitted before validation if a curve misses the band.
No held-out retuning. The final schedule, commands, physical units and
levels must be recorded before the corresponding split is run.

Controller frequency 50 Hz. Warm up under nominal control, perturb at
ticks 75–79. Scheduled probes at 85 and 105, including on sham episodes.
Each intervention lasts 15 ticks then reverts to the original base. Finish
at tick 185, even after failure (absorbing score). Compare actions at one
probe at a time holding all future choices nominal. Score a shorter horizon
ending at tick 135 for the first probe. Two-probe evaluation executes the
second decision on its own history. This is a scheduled recovery task.
No claim about detecting unpredictable onset in continuous operation.
The learner receives ten frames of the 45 raw policy inputs through decision
time plus controller ID and candidate, no event metadata or simulator state.

Record first failure (body height below 0.16 m or upright cosine below
0.5), including before perturbation, before decision and after decision.
Recovery requires no failure, and over the last 25 ticks mean planar
speed-vector tracking error at most 0.35 m/s, upright cosine always at least
0.85 and mean absolute yaw rate error at most 0.6 rad/s. Measure survival
and sustained tracking separately. Primary utility is sustained recovery
plus 0.25 times survival minus 0.1 times mean planar error clipped per
tick at 2 m/s and 0.02 per intervention. Also report absolute mechanical
work, attitude, error and action frequency. Compare to nominal with the
same physical state, policy memory, executed previous action, parameters,
time, perturbation realization and horizon. Require order-independent
branches and exact no-op replay in tests.

## Decisions and inference

Use disjoint keys for calibration, oracle validation (at least 32 trials per
family and controller), training, architecture selection, margin calibration,
held-out ID, held-out OOD and sham evaluation. Estimate oracle headroom at
the first probe for command, joint, feedback and switch independently,
including abstention, choosing maximum utility with ties to baseline.
Require at least +5 percentage points sustained success pooled with equal
weight per family and policy and a positive lower paired 95% bootstrap bound
on utility gain on independent validation. Report per-policy gains. Discard
failing libraries. If all fail, stop before learning. Oracle access to future
disturbances is optimistic. Assess ranking changes and realized regret
when choosing using the shorter horizon.

If authorized by the gate, compare risk, unconditioned absolute return,
conditioned paired advantage, calibrated abstention and aggregated training,
alongside heuristic, frozen and oracle. Compare regression, quantile,
pairwise ranking and recurrent pilots on the same rows and updates via
validation realized utility (ties to simpler regression). Calibrate margins
on separate keys. No extrapolation to formal safety. Fit three independent
seeds 11, 29, 47. For aggregation, relabel second probes from deployed first
actions and match the static budget in rows, steps and gradient updates.
Test single-controller training on the other controller without target
adaptation. No test-based model selection.

Primary contrast is conservative static vs frozen, two probes, all held-out
ID scenarios including early failures, equally weighted by family and
controller. Practical success requires at least +5 pp sustained recovery,
positive lower 95% paired bound on the success difference, neither controller
worse on average, and sham degradation no greater than 2 pp success or
0.03 m/s error (one-sided 95% bounds). Treat secondary and OOD comparisons
as descriptive. Target 96 scenarios per family per policy ID, 48 OOD,
160 sham. Average training seeds within scenario and report seed variation,
resample whole scenario keys within family retaining paired policies and
methods (10,000 replicates). For zero discordant sham failures use an exact
one-sided upper bound on probability of any harm per independent key.
Report missed gains and harmful corrections at matched states, and aggregate
closed-loop deltas separately. No claim of sufficient power from a null result.

## Resource and provenance rules

Start 2026-12-26 14:12 UTC. Hard wall deadline 2026-12-27 14:12 UTC.
Initial internal reproduction, calibration and authority screening budget
up to four hours. Profile before scaling. Only the coordinator schedules
CUDA fits under a single exclusive file lock. Workers use one CPU thread
unless allocated otherwise. Record study runs in results/cc, replay in
datasets/cc, weights in runs/cc. Never overwrite earlier releases.
Record amendments prospectively with reasons and identify already seen splits.
