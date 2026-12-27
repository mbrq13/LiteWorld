# Counterfactual Reset Sampling pilot

The experiment tests whether reachable states with action-sensitive outcomes
are more informative than states that are simply hard. Keep this pilot
separate from the published campaigns and their reserved keys 109–111.

Use MuJoCo as the physical reference, with the published CTS100 and
MoE-CTS137 controllers and the earlier bounded readout-based boost. Compare
the fixed 15-, 30-, and 45-tick durations and no-op. Compare release at
15 or 30 ticks with continuing to the next fixed endpoint. Derive the
second decision from the trajectory reached by continuing. Every matched
branch uses the same calendar of disturbances and endpoint. Timing is
jittered relative to fault onset. A chooser receives only causal
proprioception and previous delivered motor targets at its decision point.
Its intervention stage is public. Simulator time and disturbance metadata
are not features. Simulation is passive after the recorded first fall.

Draw the actuator-loss severity uniformly from 10% to 85% in alternating
whole-body, leg and single-joint patterns. Alternate persistent, partial
and full recovery schedules, including abrupt, gradual and nonmonotone
restoration. Use a forward command of 0.45–0.90 m/s. In OOD evaluation
raise the command support to 0.90–1.05 m/s and add an independently
randomized horizontal push. Changes in mass, support, terrain and sensor
latency are outside this initial experiment. Fault onset ranges from tick
55 through 85. The first intervention opportunity is 5–12 ticks later.
The clock supplies candidate opportunities and does not establish event detection.

The scenario key is the independent unit. Each key pairs controllers,
alternatives and training seeds. IDs are `split * 1_000_000 + replicate`.
Calibration 201, training 202, validation 203, nominal 204, faster combined
shift 205 and final reserves 206–208 are disjoint. Report calibration before
allocating more simulation. Treat the pilot as exploratory and never select
architectures or thresholds on split 205 or the final reserve.

Prespecified scaling criteria are at least 10% disagreements among live
termination alternatives and at least 5 percentage points of oracle gain over
the strongest fixed duration on the calibration panel. Failure closes this
physical design before prolonged fitting. The paired acquisition comparison
uses the same prefetched reachable states and simulates a query interface
that hides outcomes until a whole scenario is purchased. Count the common
prefix bank, newly exposed tails and repeated optimizer updates separately.
Use identical physical query budgets for all acquisition strategies.

Primary outcomes are recovery success and paired regret relative to the best
fixed bank outcome. Summarize separate fall, tracking, intervention time,
work, nominal retention, elapsed time, acquisition overhead and label cost.
Success follows the previous capped simulator: no fall, final half-second
mean planar tracking error ≤0.35 m/s, mean yaw error ≤0.6 rad/s and base-up
cosine ≥0.85. Report 95% scenario-bootstrap intervals and seed-specific
effects. A promotion to a locked final experiment requires a validation gain
of at least five points over the best deployable fixed/risk baseline on both
controllers jointly, positive lower paired bound, nominal harm ≤2 points and
evidence of acquisition gain at matched simulation cost. Report the number
of comparisons and keep secondary contrasts descriptive.
