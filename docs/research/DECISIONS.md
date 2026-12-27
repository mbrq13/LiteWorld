# Research decisions

## First calibration

The repository was clean at `9862e7a`. No `LiteWorld_GPU_pilot.zip` or
`release_gpu/` was found under the project or Downloads. The named prior
duration results are motivating quantities pending independent provenance.

The 24 calibration keys in split 201 returned zero eligible termination
disagreements. Frozen pooled recovery was 93.75%. All active durations
recovered on the same 97.92% of controller trajectories. Reject this scenario
distribution before training. The outcome is consistent with a restoration
or local-fault ceiling. This comparison does not identify which caused it.

## Second calibration

Before drawing split 211, use a shared uniform 50–70% loss range, whole-body
loss on two thirds of keys and two adjacent legs on the remainder. The
distribution uses persistent, 35%-restored and 80%-restored cases, late
restoration onset 30–73 ticks after loss, and the original three profiles.
The same two primary controllers, four candidate durations and terminal
metric are used. Apply the original diagnostic thresholds. Reserve separate
keys for a possible train, validation, nominal and OOD panel, and leave the
original and historical final reserves untouched.

Split 211 raised pooled disagreement to 10.94%, but hindsight improved only
3.13 points over the strongest fixed active duration. MoE showed zero oracle
gain over its own strongest duration. The constant 45-tick boost improved
pooled success from 68.75% to 80.21%. The long option generally had more
authority, leaving little additional value for selecting when to release.
This panel failed the joint physical gate and was excluded from fitting.

## Third calibration

Test a different continuation rather than increasing boost duration. Keep the
second panel's disturbance distribution and first 15 boost ticks. At the first
stopping point, the continuation switches to stance-weighted boosting for the
remaining active ticks. Both release options are still irreversible. This
contrast tests whether prolonged global boosting was crowding out alternatives
with lower or phase-specific actuator demand. The full outcome profiles on
split 221 determine whether the same diagnostic thresholds pass. Separate
splits 222–228 are registered and their labels remain untouched at this point.

The switched continuation failed too: 8.59% pooled disagreement and 1.56
points above its strongest fixed duration. Proceed with one small
acquisition-mechanism diagnostic under the second distribution, whose
calibration had the largest prespecified disagreement. Use fresh keys in
split 212 for pool acquisitions, 213 for validation, 214 for nominal and
215 for OOD. The 211 diagnostic failure still disqualifies the physical
design from prolonged training and final testing. The experiment addresses
informative label yield and estimation in a low-headroom setting.

Before starting the diagnostic, compare six acquisition rules and a
prioritized replay control at 24, 48 and 96 paired-scenario purchases with
three seeds (11, 29, 47). Prespecify direct ridge estimation as the small
common predictor. Evaluate chronological release at 15 then 30 against the
strongest fixed active duration chosen on independent calibration, with
no-op as a separate baseline. Report realized physical steps and a common
upper step cap alongside equal scenario counts. Retain clipped inverse
conditional draw weights as an exploratory training ablation. These are
not inclusion-probability weights for inference on the whole pool. Fit
compact nonlinear alternatives as an estimation ablation only if it can be
done within the small pilot budget. Final keys stay closed.

The exploratory benchmark also includes a release-risk regressor and a
fixed attitude/rotation heuristic at the uniform 96-purchase budget. The
risk threshold is 0.35 for predicted release failure. The analytical rule
uses projected gravity norm above 0.15 or angular speed above 0.8 rad/s in
roll and pitch. These controls were added after the primary pilot was run,
without looking at their scores. They remain descriptive.

The preliminary common-cap implementation stopped at a batch boundary.
The reported contrast stops before the next scenario would exceed the cap,
reusing its recorded within-batch ordering and probabilities. This reduces
unused budget without changing the equal-count experiment.

The independent review caught an inherited field that logged the sham onset
instead of the simulated gain-loss onset. The original shard bytes and hashes
are preserved. The release loader uses the authoritative `scenario.onset` for
all event-relative analyses, and the simulator outcome writer now emits it.
The error did not affect dynamics, features, recovery ticks, reward scoring,
or the acquisition contrast. The replay loader also verifies the complete
key and controller panel against the locked configuration.

## Final decision

At a common step cap, sensitivity acquired more discordant outcomes than
uniform coverage and changed validation recovery by −0.13 percentage points
[−1.69, +1.30]. Uniform sampling at 96 purchases exceeded the fixed 900 ms
point estimate by 1.04 points, with a confidence interval spanning zero.
The compact GPU ablations showed no reliable advantage over the fixed
duration. The 48 nominal keys are insufficient for a two-point harm margin.
Close the pilot before extended training. The final reserves 206–208,
216–218, 226–228 and historical 109–111 remain unopened.

Disagreement yield is distinct from deployed value. The data support doing
small, cost-accounted physical and observability checks before investing in
a stronger estimator. They do not support a preference for the proposed
sampler, privileged teacher, recurrent architecture, or residual RL upgrade.
