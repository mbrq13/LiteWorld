# LiteWorld campaign | experiment and analysis protocol

**Science anchor `8082ab1`.** The integration lock in `docs/cda/DECISIONS.md`
at `8c70c64` governs calibration, headroom and final claims. This design
uses its four families, schedules and thresholds. Later split allocations,
selection rules and diagnostic contrasts below are recommendations pending
coordinator lock. Record adoption or a dated replacement before drawing
the affected split. No campaign final key or result was generated or inspected
to write this design.
This document covers a scheduled Go2 recovery experiment in simulation. Report
separate conclusions for a change over frozen control, a change over strong
deployable alternatives and any external benchmark.

## Historical audit

I checked the [archive digest](../../results/cc/replay.sha256), unpacked
the [CC release](../cc/REPRODUCE.md) in this worktree and ran
`scripts/cc_verify_fit.py` and `scripts/cc_replay.py verify` on one CPU thread
with CUDA hidden. The 42 fit checks passed, including 19,008 matched selector
decisions. The verifier reproduced the authority decision and all 36 method
and seed choice streams on ID, faster commands and sham. The historical
[improvement decision](../../results/cc/decision.json) was **false**.

I also reconstructed the primary trajectories independently of the CC report
functions. For each saved `static-conservative` triple `(u,v,j)`, require
agreement of key, controller and family between first row `i` and second row
`j`, second roll-in `u`, and equality of the entire first continuation
`full[i,u]` with the second no-op `full[j,0]`. Require zero choice after
failure. Compare `second.full[j,v,0]` with `first.full[i,0,0]`. Direct
resampling of the resulting key means and the new [analysis helper](../../src/liteworld/campaign/statistics.py)
agreed on all three splits.

| Historical ID comparison | Saves / losses across three fits | Change in recovery, pp [paired 95% interval] |
| --- | ---: | ---: |
| CTS100 | 221 / 37 | +10.65 [8.22, 13.02] |
| MoE-CTS137 | 6 / 11 | −0.29 [−0.87, 0.29] |
| Both | 227 / 48 | +5.18 [3.94, 6.39] |

There were 576 independent ID keys. Pooled seed effects were +5.21, +4.95
and +5.38 pp. The faster-command estimate was +4.46 [3.41, 5.44] pp in
288 keys. All sham endpoints matched frozen outcomes on 160 keys, with
a 1.855% one-sided upper bound for any loss. The modest negative MoE point
estimate failed the old nonnegative-mean rule. Its interval includes zero.
These are checks on archived branches and decisions, without new simulation
or training. Quarantine all historical test splits from fitting, calibration,
choice of bank, tuning and new estimates.

## Manifest contract

Use independent **scenario** keys. Shared controllers, fits, comparators,
severities on a calibration curve, probes and counterfactual branches are
repeated observations. Use a fresh output root. Record the following compact
manifest descriptors before sampling. Split 101 is already specified by
`src/liteworld/campaign/screen.py` at `8c70c64`. Counts are independent keys per named
family with both bases on every key.

| Split | Purpose | Families | Count | Allowed use |
| ---: | --- | --- | ---: | --- |
| 101 | Calibration | four | 20 | Sweep five levels per family under frozen control |
| 102 | Preflight | sham | 64 | Check unmodified policies, reset and scoring |
| 103 | Authority screen | four | 64 | One independent check on the locked bank and levels |
| 104 | Development | four | 160 | Fit on eligible histories, collect roll-ins |
| 105 | Selection | four | 48 | Compare declared architectures and ablations |
| 106 | Calibration of abstention | four | 64 | Set margins on reached histories |
| 107 | Validation | four | 64 | Lock one candidate and strongest alternative |
| 108 | Validation nominal | sham | 64 | Exclude unsafe settings during selection |
| 109 | Final ID | four | 240 | Primary recovery test |
| 110 | Final shift | four | 64 | Faster commands, descriptive |
| 111 | Final nominal | sham | 320 | Confirm noninferiority |

Use `key = split * 1_000_000 + family * 10_000 + replicate`, zero-based
replicate below the stated count, and family order force, actuator, payload,
friction, sham. All counts are below 10,000 and family
indices below 100, so ordinary integer division recovers the split unambiguously.
The prior CC splits were 1–9. Exclude disposable profile split 900. Reserve
unused indices and never compact around a skipped cell. Use the full
integer to initialize an independent PCG64 stream.
Explicitly set the shift flag from the new manifest. The old
[`cc.study.decision`](../../src/liteworld/cc/study.py) hardcodes split 8.
Keep training randomness independent of the scenario stream.

Store the descriptor hash, ordered family list, controller and model digests,
physics and collector revisions, bank order, time and command schedule,
stratum, level, roll-in and fit ID with the corresponding shards. Commit the
descriptor and code before collection. For each opened split, validate the
ordered expected key set against the realized table and save its digest.
Check common physical draws and no duplicate or missing cells. Keep the
results of every attempted setting. A key with multiple levels or probes
stays in one split. Never fill absent pairs by dropping a scene or substituting
another key. Resume only identical jobs and record interruptions. A simulator
reset, invalid state or unmatched branch stops acceptance pending an audit.

Open final splits together only after a signed-off record of gates, endpoint,
candidate, comparator, seeds, checkpoint hashes, budget and analysis code.
Do not run an early final sample, choose favorable seeds, extend after a near
miss or adapt between final splits. A resource shortfall before opening calls
for a dated revised design and precision calculation. An incomplete final
panel remains inconclusive. A changed method after unblinding requires another
prospective experiment on disjoint keys.

## Recovery task and development gates

Use [CC physics](../cc/PHYSICS.md) with the
[absorbing-failure amendment](../cc/AMENDMENTS.md) and campaign-specific
levels, timing and commands. The five calibration levels in increasing
severity are 95/125/155/185/220 N for force, 0.45/0.55/0.65/0.72/0.79
fractional motor loss, 6/10/14/18/22 kg for added mass and
0.50/0.75/0.90/0.97/0.995 fractional friction loss.
Pair the same controller history, previous executed action, command, onset,
direction, evolving physical parameters and rollout horizon across methods.
Check uninterrupted no-op identity, replay after restore and branch-order
invariance on development keys. Keep the nominal command for scoring, even
when a correction alters the input to the base controller.

Use 50 Hz control. Reinitialize PCG64 from the key after the default reset,
draw onset uniformly from ticks 61–79 inclusive, then speed uniformly on
[0.50, 0.88) m/s for ID and nominal or [0.90, 1.00) for shift, then bearing
uniformly on [0, 2π). Use the campaign setup function with distribution
`speed` for shift. Probe at tick 90 and run to 205. Treat a short endpoint
at 145 as diagnostic. Lock durations, amplitudes, any additional probes
and stop rules before the authority screen. Return to the same actor after
release. Sham has identical scheduling with zero perturbation.
Only observation history, the allowed controller identity and candidate
information are available to a selector. Withhold event parameters, future
outcomes and simulator state. If a second decision is used, evaluate it
on the history generated by its own first decision. Count a predecision failure as zero
success with forced abstention in every method.

The primary endpoint is **sustained recovery**. Require no substep with
clearance below 0.16 m or upright cosine below 0.5. In the final 25 ticks
require mean body-frame planar velocity error ≤0.35 m/s relative to the
original command, mean absolute yaw-rate error ≤0.6 rad/s and minimum
upright cosine ≥0.85. Report survival, raw tracking error over all trials
and survivors separately, work through failure, peak tilt, action frequency,
saves and harms, latency and [CC utility](../cc/PROTOCOL.md) both with
and without the 0.02 charge per intervention as secondary outcomes. Report
early failures by controller, family and method.

1. **Baseline.** Require ≥90% unperturbed sustained success for *each*
   frozen CTS100 and MoE-CTS137 policy on preflight and exact reset replay.
   Protect the stronger policy in its own comparison. Do not substitute a
   weaker policy when the gain is small.
2. **Discrimination.** Within each family choose a common severity on
   calibration keys only. Prefer levels with ≤10% predecision failure
   separately on both bases, minimize the larger absolute deviation from
   50% frozen success, then prefer lower severity. Stop if a family has
   no eligible level. Freeze the physical levels and exact ordered library
   before opening the screen. On that independent screen require at least
   two families per base that each satisfy both 20–80% frozen success
   inclusive and ≤10% early failure. Keep all four families, including
   ceilings and floors, in the estimand. A controller-specific severity
   sweep is a separate targeted analysis. Do not pool such sweeps as if
   the controllers had faced the same distribution.
3. **Headroom.** At the first scheduled probe (tick 90), when reachable, run
   each correction and no-op to the full horizon with no later correction.
   Maximize sustained success first and utility second, with no-op first
   on exact ties, then fixed bank order. Require ≥5 pp unconditional
   oracle gain and a strictly positive lower paired two-sided 95% bound
   on recovery gain on *each* controller for the proposed library.
   Use one pair per key and controller with `liteworld.cc.stats.paired`
   for this deterministic comparison. Benchmark the original library on
   identical states and report paired incremental headroom, including
   overlap of rescued scenarios. Report reachable fraction,
   fraction of nominal failures recoverable, best state-independent
   action chosen on development data and fraction of oracle gain realized
   by each learner at the same horizon and probe budget. Use a separate
   validation table for this comparison after fitting. Hindsight is
   optimistic and a one-probe oracle cannot bound a two-probe policy.
   If a gate fails, report the failed
   gate and stop this confirmatory path before fitting or final access.

### Competitive comparison

On identical keys compare the unchanged base, fixed-action and observation
heuristics, unrestricted and selective action-conditioned risk (including
no-op), a direct absolute-outcome predictor, a paired-gain predictor,
and the prior conservative CC deployment when its
inputs and actions are compatible. Include action abstention in every
learned comparison. Match available observations, action set, roll-in data,
label and update budgets where testing a modeling change. Report the
frozen prior system separately if its training budget differs. Record
training and inference cost and time spent on search. Score hindsight
separately. Exclude any arm that uses future information from deployment
ranking.

Declare the ordered list of candidate settings and comparator settings before
selection, with equal tuning allowances for learned competitors. Fit on
development only, estimate normalizers on reachable training states only,
select architectures by mean realized utility on selection, then tune
abstention on its own keys by that same objective. Resolve exact ties by
declared order. For one probe use every margin key. For two probes
reserve the first half of each margin stratum for probe one and the second
half for probe two, running the frozen first rule to obtain probe-two histories. For each candidate
lock a corresponding selective risk control by matching its per-probe
intervention rate on margin keys as closely as the predeclared grid
permits. Give ties to fewer actions, then grid
order. Report actual rates and unrestricted results. Never adjust cutoffs
using the final prediction distribution. On validation, advance a setting only
if its nominal validation has zero harmed keys and mean raw error increase
≤0.03 m/s. This is a screen, too small to establish the nominal guarantee.
Rank candidates by the smaller of the two controller recovery gains versus
frozen, then pooled recovery, then utility, then declared order. For the
strongest comparator maximize pooled recovery first, then the smaller gain,
then utility, then declared order. Lock one winner in each list. Always include frozen
in the comparator list. If no candidate passes, stop. Report all attempted
settings, validation results and the comparator chosen before final access.

## Primary analysis

Use three independent fits per learned method (11, 29, 47), pairing fit
indices across methods. Preserve a single deterministic control per
key and controller, referenced in all three pairs. For each endpoint form
candidate minus comparator on the same key, controller and fit. Average
within key across the three fits and across controllers for pooled estimates,
then across keys within each family and equally across families. Report
paired changes in percentage points for success. A positive cost difference
is an increase. Absolute rates use the same weights.

Use the [matched panel helper](../../src/liteworld/campaign/statistics.py)
with the locked `{key: family}` mapping, controller names and rows of
`(key, controller, seed, candidate, reference)`. Run `paired_effect` separately
for each comparator and endpoint. The helper rejects missing, duplicate,
nonfinite and out-of-schedule observations. For each interval sort families
and keys and use the [CC bootstrap](../../src/liteworld/cc/stats.py) with
NumPy PCG64 seed 9401. Draw 10,000 replicates sampling whole keys with
replacement within each family at its original size. Use common draws
for aligned contrasts. Report linear 2.5th and 97.5th percentiles.
Intervals condition on the three fits. Report each seed effect, sample
standard deviation and three leave-one-fit-out means overall and per base.
Three fits offer limited information about retraining variation. No choice
of best seed and no resampling fits as independent scenarios.

**Joint success over frozen** requires all of the following on the locked
ID and nominal panels, using unrounded values.

- Pooled ID recovery gain ≥5 pp (one additional recovery per 20 scenarios
  on average) and a strictly positive lower two-sided 95% bound. Require
  positive lower bounds on each base as well, and no negative pooled seed
  estimate. The magnitude rule concerns the point estimate. The lower
  bound tests improvement over zero.
- On IID nominal keys, mark a key harmed if *any* paired controller and fit
  loses a frozen success. Require its exact one-sided 95% Clopper–Pearson
  upper probability ≤2%. This conservative bound also limits mean success
  loss. With 320 keys, two harmed keys give 1.954%, three give 2.405%.
  Also require the one-sided paired 95th percentile of the pooled increase
  in mean raw tracking error ≤0.03 m/s. Report per-controller error bounds.
  Call `nominal` with both binary successes and both raw errors in candidate,
  frozen order. Noninferiority applies only to this simulated distribution.

**Competitive improvement** additionally requires a strictly positive lower
paired 95% bound for pooled recovery versus the strongest locked deployable
alternative. Require the same contrast directly against matched selective
risk for a specific claim of superiority over risk. Name the actual
comparator. If frozen wins selection, a win against it alone cannot
establish superiority over other competitors. Present controller
and seed sensitivity for this contrast too. Claims are nested conjunctions,
with no rescue from another endpoint, setting or shift. Treat family,
mechanism, shift and other method comparisons as descriptive. Report failed
criteria and all denominators even when pooled recovery improves.

For planning, 960 ID keys give an approximate 95% half-width of 2.8 pp for
a per-controller paired binary contrast with 20% discordance, using
`1.96 × sqrt(0.20 / 960)` as a conservative approximation under that
assumption. At 40% discordance the half-width is about 4.0 pp. These
illustrations assume independent scenarios and no gain in precision from
averaging fits. They do not promise power for the joint gate or imply that
a failure proves equivalence.

## Controller dependence and generalization

Sharing a disturbance draw leaves the policies free to reach different
states. Diagnose *continuation* dependence separately. On the authority
screen cross prefix controller and tail controller in both directions.
For each reachable prefix and action, hold the executor fixed through release.
Continue from identical release state with each tail, using its own shadow
memory from the actual executed history. Apply the identical switch boundary
to no-op and retain switch-only results. For tail c and action a define
`A(c,a) = U(c,a) − U(c,noop)`. Compare `A(c,a) − A(d,a)` and the regret under
c of selecting the best action for d. Report ties, changes of best action,
and changes with ≥0.02 utility regret in both directions, the equivalent of
one intervention charge. Resample keys with all sibling branches intact.
If executor and tail both change, attribute the contrast to their joint
change. Keep this diagnostic distinct from gains on native trajectories.

For a claim about *using* controller information, compare matched against
descriptor-blind and deliberately mismatched descriptors with identical
decision budgets and access to the same history. Report both contrasts,
including negative transfers. These are secondary unless separately locked
with their own primary criterion. Do not infer transfer to arbitrary
controllers from two related actors. A genuinely unseen target must be
excluded from all development, including level and bank choice, fit
statistics, architecture, descriptor training, switch labels, early
stopping and calibration. Document any target queries and adaptations.

## External benchmark feasibility

I reran [the Stress verifier](../../scripts/cc_stress_verify.py) on the
archived seed logs and compared its output byte-for-byte with the
[126-cell table](../../results/cc/gauge/stress.csv). The frozen CTS100 and
MoE-CTS137 native scores were 0.553935 and 0.673432. These are historical
measurements under the [pinned evaluator](../cc/STRESS.md). No new
intervention system was tested in that evaluator for this audit.

| Evaluation | What is comparable | What would be needed |
| --- | --- | --- |
| [RoboGauge Stress](https://github.com/wty-yy/RoboGauge/blob/master/README.md) | Native composite including level search and tracking, joint limits, power, stability, smoothness and margins | Preserve the pinned adapter, simulator, noise, delay, goals, resets, seeds, all seven terrains × nine frictions, search and scoring. Export an autonomous wrapper with a causal trigger or a fully specified policy clock. The evaluator supplies no LiteWorld event oracle. |
| [Public Go2 models](https://huggingface.co/wty-yy/go2_rl_gym_data) | Frozen alternatives on our identical schedules, or native scores from identical Stress runs | Check actor digests, observation order and history, gains, reset and command scaling against [the controller audit](../cc/CONTROLLERS.md). The Lab model needs its own adapter. A public score attached to a different export is context only. |
| [Barkour](https://research.google/blog/barkour-benchmarking-animal-level-agility-with-quadruped-robots/) and [LocoMuJoCo](https://github.com/robfiras/loco-mujoco) | Obstacle completion and time, or imitation and motion quality | Both require different tasks and scoring. Neither supplies a directly comparable paired scheduled-recovery percentage. |

The historical pair cost 11.60 CPU core-hours. At the same throughput one
full added wrapper costs roughly 5.8 core-hours and six wrappers roughly
35, before selector overhead and any changes in levels reached. Profile
reset and action parity and inference cost first. A partial grid is a
development diagnostic only. For an external performance claim run the
entire unchanged native pipeline for each locked system and report all
seeds, components, failures and levels. Also report matched-level comparisons
separately if available. Level-search gains can dominate the headline. The
native lower-half composite and terminal success probability have different
units, so keep separate tables and avoid a leaderboard or hardware claim
from local recovery data.
