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
