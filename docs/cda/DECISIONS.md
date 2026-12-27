# Adaptive physical intelligence campaign

Historical science anchor: `8082ab1`. Integration starts from the public descendant
`a0d3fdb` to retain the released paper and demonstration history. Neither the
new development data nor the new experiments use the historical held-out data
for tuning. The historical replay audit is descriptive.

## 2026-12-27, initial decision

The cross-controller criterion failed historically. The two largest historical
CTS cells accounted for 172 of 179 net gains over frozen control. MoE had
ceiling recovery under the archived actuator and payload conditions, while the
pooled difference versus candidate-specific risk includes an intervention charge.
We will measure benchmark discrimination and recoverability for each controller
before committing to a method or scaling training. Matching achieved coverage
and comparing unpenalized utility are required controls.

Pursue three falsifiable hypotheses in parallel.

1. More useful physical authority exists outside short, global recovery
   templates. Test bounded proportional residuals and longer command or residual
   schedules with the same actor and restored state. Check delivered corrections,
   downstream recovery, and effect over the existing library equally on both
   controllers. An oracle result is hindsight opportunity.
2. A history of observable commands, executed actions, and joint response can
   identify recoverable shifts well enough to improve decisions. Test physics
   supervision against equal-capacity generic history and action removal, with
   fault severity and condition labels confined to training or diagnostic oracles.
   Require independent control gains beyond prediction accuracy.
3. Some useful gain can be allocated by a paired utility model after controlling
   action frequency. Compare paired advantage, absolute return, candidate risk,
   and constant or analytic correction at controlled matched interfaces.
   Distinguish evaluation on the reached state from simulated ranking regret.

Initial sources already cover same-state allocation on frozen gaits (Li,
arXiv:2607.21867), latency and execution of action chunks (arXiv:2612.13137),
and gated residual adaptation (arXiv:2609.25687, arXiv:2603.07775).
Cross-controller deployment, identifiability and controlled negative results
are empirical questions. They carry no priority claim.

## Development freeze

Start with four family sweeps on common keys from a dedicated
`101000000` namespace: sustained force, global actuator gain loss, payload,
and friction. The sweep is descriptive, uses 20 scenarios per family and
severity, and leaves intervention and sample-size choices to independent
validation. A later distinct namespace will be used for architecture, training,
margin calibration and final tests. Numeric range, seed generation and absolute
decision times are in the acquisition script. Retain floors, ceilings and
pre-decision falls. Each severity uses identical command, onset and bearing
draws under both CTS and MoE.

Before scaling require at least two qualifying families per controller with
20–80% baseline recovery and at most 10% pre-decision falls. Require per-controller
single-probe oracle gain of at least 5 percentage points and a positive
lower paired 95% bound on independent validation for the chosen action family.
Use a common distribution for comparative claims, report controller-specific
strata separately when common severities obscure discrimination. Per-controller
tuning of the stress distribution can support a targeted assessment with its
own explicit estimand.

Principal final success requires a pooled gain of at least 5 percentage points,
a positive lower paired 95% bound pooled and separately per controller, and
nonnegative pooled gains for all three independent training seeds. A competitive
claim additionally requires a positive lower paired bound over the strongest
deployable validation comparator. Require 320 independent nominal keys and
one-sided upper 95% bounds of 2 percentage points on any recovery harm and
0.03 m/s on increased tracking error. Use paired whole-scenario resampling
within families with seeds kept together, report seed-specific results and
sensitivity to seed removal. Final data are evaluated once after locking code,
checkpoints, chooser, comparators and metrics. These requirements govern
positive claims even if the available budget yields only a diagnostic report.

The local budget is 48 hours from the first campaign run. This phase uses CPU
simulation and a central job queue. CUDA allocation requires passing the
physical opportunity gate and profiling representative jobs. Preserve the
watchdog registry and keep event data out of the manuscript as scientific evidence.

## Authority design lock after calibration

The uncapped calibration found 100% sustained success across all tested
friction levels and a near step transition for MoE actuator loss. At 185 N,
CTS and MoE recovered in 60% and 50% of draws. A single point near each
controller's actuator or payload transition would leave the other controller
near a floor or ceiling. The independent authority panel uses the same
fixed two-level mixture for both controllers in each of those families.
The 0.60 actuator level interpolates the calibration grid and was also used
in the independent clipped-interface development pilot. The full lock is
in `configs/cda_authority.json`. The change to imported pre-gain torque caps
means the authority panel must pass its own nominal and discrimination checks.

Before opening split 103, add an explicit duration ablation at 45 ticks for
joint extension and two proportional responses. Their use is scheduled at one
probe, with the original actor acting throughout and at least 70 unassisted
ticks after release. The prior worker pilot saw one extra CTS rescue and no
extra MoE rescue from brief torque-shaped feedback. Longer support tests whether
brief intervention authority was the limiting factor under persistent changes.
Retain capped nominal, the existing library and the three duration extensions
in every eligible trial. Keep all scopes, including friction, in the analysis.

## Conditional learning pilot lock

Use the least complex bank passing split 103 in order fixed, shaped, duration.
If none passes, stop this pilot and diagnose the failed gate. The gate uses only
frozen outcomes, no-op replay and privileged hindsight branch outcomes.

Pilot split counts are smaller than the eventual confirmatory design. Per
family, use 48 keys for fitting (104), 32 for selection (105), 24 for margin
calibration (106) and 32 for validation (107). The last three splits add 32,
32 and 64 disjoint nominal keys respectively in family index 4. The final
splits are reserved and the pilot code never opens them. Models use three
prespecified seeds and 320 CPU updates each. Evaluate a paired success loss,
absolute success regression, binary failure risk and paired utility. Ablate
identity channels, previous actions and the joint-response auxiliary loss.
Include frozen, one globally selected fixed action and the old LiteWorld
selector using its unchanged weights at the new probe, with the same capped
base interface and only one decision for all arms.

Calibrate all fitted arms at requested 10%, 30%, and 60% upper intervention
frequencies on the same perturbation histories, and suppress scores no larger
than the highest nominal calibration score. Report realized coverage on new
keys. Use selection recovery, charged utility and lower coverage in that order
to rank nominal-eligible paired arms and independent baseline alternatives.
Require zero observed nominal harm and an error upper bound of 0.03 m/s in
the selection and validation pilots. In validation, require the prespecified
recovery effects and a positive lower bound over the selected alternative.
The small nominal pilots cannot establish final noninferiority. A randomized
comparator draws from the paired behavior learner's controller-specific action
frequencies on perturbed margin keys, using the same mixture on all live
evaluation episodes. This estimates allocation gain at prospectively matched
frequencies without supplying the perturbation label at evaluation. Residual RL and deployment
across independently developed bases remain separate comparisons.

## Timing diagnostic lock

The outcome-blind reviewer proposed a 32-key independent sustained force
diagnostic using the unchanged fixed bank at probes 82 and 90. Adopt this
as a mechanism test before observing timing outcomes. Use 185 N, keys
112000000–112000031, endpoint 205, both actors and the same capped stance.
Report early failures, paired unconditional oracle rescue, and overlap.
The timing result does not alter the authority or final thresholds.

## Targeted early-force follow-up

Split 112 produced four extra MoE hindsight saves at tick 82 versus tick
90 on 32 force keys. The fixed bank and nominal continuation were the same.
Before fitting, test whether the earlier headroom is learnable on a new,
force-only development distribution. Use equal mixtures of 170, 185 and
200 N and common paired draws. Keys 115000000–115000047 supply the training
set. Keys 116000000–116000047 supply validation. Separate sham keys use the
same prefixes plus 10000. Compare paired success to candidate risk, frozen
control, and the action with best mean training recovery. Calibrate zero
nominal correction on training sham separately from perturbed training.
Report fit seeds 11, 29, 47 with one scheduled decision at tick 82 and the
original tick-205 endpoint. This tests a scoped hypothesis. It cannot
substitute for the four-family architecture gate or a final test.

## Pilot acquisition audit

The pilot split descriptors are sorted JSON. Their observed family offsets
are actuator 0, force 1, friction 2, payload 3, and sham 4, within the
previously locked million-key split intervals. This changes the mapping
of independent RNG keys to families relative to the narrative protocol.
The completed training acquisition retains its recorded descriptor. Subsequent
checks use those immutable descriptors and verify complete shard membership,
hashes, and horizon before fitting. Qualification is reconstructed from the
verified authority panel at pilot startup.

Before any four-family fit, a hardware probe using its training inputs
measured median 2.48 s on CPU and 1.09 s on CUDA for 160 updates, with
34.5 MB peak CUDA allocation. The 21 four-family fits use the exclusive GPU
queue in float32. The early-force and continuous residual pilots remain CPU
workloads. The device allocation leaves the experimental arms and labels fixed.

## Optional controller preflight

Test the publisher's pinned HIM21 and DreamWaQ119.5 exports on fresh keys
117000000–117000031 (nominal) and 117010000–117010015 (185 N force), using
the same capped Go2 physics and a candidate-free probe. Record sustained
baseline recovery and branch replay consistency. The check does not admit
these exports as final comparators, import weights into Git, or tune on them.

## Campaign adjudication

All three banks passed the authority screen. The prespecified smallest bank
entered the four-family pilot. Its selected paired model gained 0.78 points
on validation, with a 95% interval of −0.65 to 2.34. The validation comparison
against the selection-locked risk baseline was −1.30 points [−3.52, 0.78].
The paired model failed the effect-size, uncertainty and competitive gates.
The larger study already included an independent authority iteration, an
intervention timing intervention, a phase-conditioned alternative, and a
targeted early-force pilot followed by bounded continuous residual RL.

Close this campaign as a negative competitive result. The useful finding is
the separation between feasible corrections and reliable deployment choice.
The early-force decomposition attributes most missed opportunities to
abstention while also identifying harms from active choices. The privileged
push-vector ridge diagnostic failed at this budget, leaving both observability
and estimation as plausible contributing causes. Additional architectures
would require a new prospective development question and independent splits.
Final splits 109, 110 and 111 remain unopened. No result establishes
cross-family learned superiority, real-world safety or nominal noninferiority.
