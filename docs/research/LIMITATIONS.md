# Scope and limitations

The simulator uses two frozen and related Go2 policies. The disturbance
calendar approximates gain loss and recovery with explicit actuator model
changes. It does not identify a physical failure mechanism, noise process,
thermal dynamics or hardware safety envelope. Candidate timing comes from
the experiment. The stopping model starts after 15 ticks of preselected
boosting even in sham episodes, so the study does not establish nominal
noninferiority of a deployable start-and-stop policy. Applied joint targets
respect the inherited pre-gain torque clipping at every physics substep.
The recorded saturation metric counts clipping demand at the final substep
of each control tick and is a proxy for sustained saturation.

The acquisition experiment uses prefetched outcome banks with hidden labels.
The saved state replay audit executes selected queries on the reference
simulator and checks their full outcomes and cost. This is evidence for the
sampler interface. It does not measure end-to-end gains from collecting fewer
simulation outcomes in a production online loop. The active prefix to the
later stopping time is paid for every pool scenario. Multiple checkpoints,
actions, policies and training seeds for a scenario stay in one split.

The intervention can only be shortened after it begins, and thresholds
compare one-step fixed continuations. The resulting policy is a causal,
limited stopping rule, without a proof of optimality for an unobserved
disturbance or for reactivation and other residual actions. Pool scores
approximate difficulty, action sensitivity, or epistemic spread. No causal
claim attaches to a fitted importance weight from sequential without-
replacement draws. Such weights are clipped heuristics, and the diagnostic
reports effective sample size accordingly.

Open-loop accelerator parity is a prerequisite for a physics port. It does
not establish solver equivalence after active control, faults or falls. Major
terrain variation, continuous multi-action PPO and independently trained
third-family intervention transfer were not part of this negative pilot.
Final reserves were withheld under the prospective thresholds.
