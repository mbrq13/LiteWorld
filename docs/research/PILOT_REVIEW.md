# Independent review of the reset sampling pilot

**Verdict at `265ff8c` — retain the small acquisition diagnostic and stop
the scaling path.** All three calibrations fail the joint physical screen.
The strongest evidence is reproducible branching from a shared active
trajectory. The central scientific risk is that finding many disagreements
between adjacent durations can teach a rule to continue almost everywhere,
leaving little scope to beat a constant. No conclusion about learned
performance follows from this review.

I reviewed the code at that revision, the three calibration manifests and
summaries under `runs/crs`, and the [decision log](DECISIONS.md). I used a
temporary source export, the existing CPU environment and pinned actor
assets for small calibration checks. I generated timing and cost counts
from the training schedule alone. I did no fitting, inspected no diagnostic
outputs or validation, nominal or OOD panels, and left all reserves closed,
including 109–111. This is a pre-outcome review. It cannot attest to what
other processes have read or to the contents of uninspected shards.

## What the screen actually measures

The [protocol](PROTOCOL.md) requires both ≥10% disagreement among live
adjacent duration decisions and ≥5 percentage points of hindsight gain
over the best fixed active duration. I converted the pooled rates in each
calibration `complete.json` to successes. Each key contributes both actors.
The oracle takes the maximum over 15, 30 and 45 ticks **per trajectory**.
Its comparator takes the maximum of the three aggregate counts. No-op is
reported separately. Disagreement counts two possible transitions per
trajectory, masked by eligibility at each transition.

| Calibration | Keys | No-op | 15 | 30 | 45 | Active oracle | Disagreement | Gain over best active |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 201 original | 24 | 45/48 | 47 | 47 | 47 | 47 | 0% | 0 pp |
| 211 stress | 48 | 66/96 | 66 | 73 | 77 | 80 | 10.94% | 3.125 pp |
| 221 switched | 64 | 90/128 | 90 | 99 | 104 | 106 | 8.59% | 1.563 pp |

**45 ticks is the correct common calibration baseline for the stress
diagnostic.** Its 11 extra successes over frozen control are available
without learning. Only three more are available to the active oracle on
this panel. If controller identity is available, a calibration-only
schedule of CTS 45 and MoE 30 achieves 34 + 44 = 78, leaving two. MoE's
own 30-tick constant already matches its oracle. Keep the declared common
45 comparator and report the controller-specific alternative separately.
Calibration maxima are descriptive and cannot bound gains on new keys.
The switch also changed keys, so a difference between 211 and 221 cannot
isolate switching. Choosing 211 after screening three panels makes it a
development choice. It does not reverse the failed screen.

The [stress configuration](../../configs/crs_stress.json) supersedes the
original distribution for this diagnostic. The shift is 50–70% gain loss,
global or two legs, with 0%, 35% or 80% of the lost gain eventually
restored. Start occurs 5–12 ticks after loss and restoration starts
30–73 ticks after loss. The first release decision at start + 15 always
precedes restoration. At start + 30 only **5/48** calibration schedules
and **16/144** training schedules have experienced any restoration in a
completed step. I counted `residual_loss(s, s.start + 29) != s.loss`
before any eligibility filtering. The experiment mostly tests persistence
under loss. Do not attribute a stop to detecting returned gain without
showing exposure and an observable response.

## State restoration and timing

The [collector](../../src/liteworld/reset_learning/collect.py) serializes
integration state, mass, friction, gains, previous executed action, nine
frames, the scoring window, both actor memories and the trial fields
including the disturbance calendar. Contacts are diagnostic data. MuJoCo
reconstructs them. The [simulator](../../src/liteworld/reset_learning/sim.py)
uses the same fixed calendar on each tail. Ending a correction leaves
controller memory intact. The shared prefix to +30 is valid for a policy
that continues at +15, because it takes exactly the same actions until +30.
The active branch automatically expires after 45 ticks.

I ran the four [CPU tests](../../tests/test_reset_learning.py) successfully.
I also checked both actors on calibration keys `211000002` (stress) and
`221000007` (switch). For each of the four actor–key pairs I round-tripped
start, +15 and +30 through compressed NPZ in memory with pickle disabled.
I compared integration arrays, parameter arrays, actor memories, previous
action, frames, tail and parsed metadata, then restored and checked the
public history. I ran durations 45, 30, 15, 0 from the +30, +30, +15 and
start snapshots, respectively, releasing immediately except for 45. All
16 final integration arrays, both actor histories and outcome dictionaries
matched separately executed trajectories from reset. Prefix plus tails
cost 5,680 and 5,140 substeps per actor on the respective keys. The switched
reference explicitly changed boost to stance at +15 for longer durations.
These fixtures do not certify the entire bank, contact equality or other
simulator versions.

I also compared `211000008` with the same scenario except `restored=0`.
On both actors the start and +15 histories matched exactly, and +30
differed. Here start is 94 and abrupt restoration begins at 117. This
checks a hidden-future change across one decision boundary.

**Correct two replay hazards before release.**

1. `ResetSim.configure` calls `reset("sham", 0, key)` but leaves the
   inherited `_trial.onset` in place. The inherited `metrics()` logs that
   sham value. On the two fixtures `outcome["onset"]` was 76 and 79 while
   `scenario.onset` was 61 and 82. Physics and the recovery streak use
   the latter. The discrepancy corrupts event-relative analysis even when
   restored and uninterrupted logs agree. Use the scenario clock, document
   a versioned correction for old logs and assert agreement in new runs.
2. The switched +15 snapshot is saved **before** the transition to stance.
   Resuming it unchanged for a continuation would keep boosting. Explicitly
   execute the switch or resume the saved +30 prefix as the current
   [live audit](../../src/liteworld/reset_learning/live_audit.py) does.
   Also bind controller identity to the serialized record. `unpack`
   takes identity from the caller, so the base restore guard alone cannot
   detect relabeling a file. Pin the actor order, limits, passive-fall
   setting, environment and source hashes.

## What the acquisition comparison identifies

**No held-out label path found in the reviewed fit calls.** In
[acquisition.py](../../src/liteworld/reset_learning/acquisition.py),
one purchase removes a whole training key and returns both actors and
both stages. The score uses the full training pool's public histories
and only purchased live labels. Pool-wide centering and both +30 histories
are permissible training information under the paid prefix design. They
would be lookahead at the first deployment decision. The ridge and
[neural](../../src/liteworld/reset_learning/neural.py) predictors process
each stage independently with purchased live scaling. The selector checks
the second prediction only after continuing. The failure mask is external.

This is logical separation inside one process. All outcomes exist in
`_rows`. Both analysis entry points load all evaluation panels before
fitting. The [ridge driver](../../src/liteworld/reset_learning/diagnostic.py)
checks disjoint keys, whereas the neural entry point lacks that check.
Both trust membership from each completion marker. An internally consistent
wrong split or missing whole key can pass the loader. Before any prospective
test, validate the expected split × key × actor product, stage order,
scenario draws and file digests against a locked external manifest. Separate
fit and evaluation processes. Test that changing unpurchased outcomes
cannot change the next batch and that replacing +30 inputs cannot change
the first decision. Preserve the acquisition trace. The checkpoint field
`keys` contains zero-based sorted pool indices, so export the index-to-key
mapping or actual IDs.

**Target mismatch limits the mechanism claim.** At +15 the label compares
30 against 15, although continuing permits a later choice of 45. For
outcomes `(0, 0, 1)` the first label is zero even though continuing twice
wins. Conversely, adjacent disagreement can reward a row where 45 already
wins. The strict 0.02 threshold is a decision margin. All active durations
initiate one edit, so the historical per-edit charge does not distinguish
them. Report signed transition counts, wins and losses against 45, and
the share of acquired keys with a win over 45. Compare sensitivity with
uniform and with the implemented intermediate-difficulty score at the
same cap. The sensitivity score adds squared mean predicted difference
and ensemble spread to difficulty. Separate those terms before attributing
an effect to either. The `priority` control is a second residual-weighted
ridge solve on uniform purchases. It does not adapt physical collection.
The decision log lists that control at 24, 48 and 96 purchases. The
driver includes it only at 96 and omits it from the cap comparison.
Disclose the missing cells when reporting the registered comparisons.
Clipped inverse sequential draw probabilities are a training heuristic.
They do not recover inclusion probabilities for the finite pool.

## Cost audit

For start tick `s`, a paired key costs `20 × (s + 30)` prefix substeps.
The four tails per actor start at `s, s+15, s+30, s+30`. Their joint cost
is `20 × (745 − 4s)`, including no-op. This agrees with the collector's
full trajectory plus three release tails, with passive steps still charged.
The prefix and tail ledgers have different denominators.

I regenerated only the split-212 start times from the pinned generator.
The full prefix charge is **312,800** substeps. Buying all tails adds
**1,240,000**, for **1,552,800** in the prefetched training bank before
audits or retries. The 550,000 tail cap gives **862,800** total allowed
per simulated acquisition run. Sorting paired costs gives these bounds
over all subsets of each size.

| Purchased keys | Minimum tail steps | Maximum tail steps |
|---:|---:|---:|
| 56 | 442,800 | 522,560 |
| 64 | 510,160 | 592,480 |
| 72 | 578,560 | 661,440 |
| 96 | 788,480 | 863,840 |

Thus the cap admits **56 or 64 keys** in complete batches of eight,
depending on order. The 96-key arm always exceeds it. `matched_cap` takes
a prefix of an already generated 96-key trace. Since decisions depend only
on prior purchases and prefix data, the retained sequence is feasible
online if the next batch cost is checked before buying its outcomes.
Report actual slack, counts and per-seed costs. Equal caps do not imply
equal expenditures. A cheaper control could skip the unused no-op tail
or sample fewer prefixes. Charge any such alternative consistently.

The replay experiment can estimate label yield under that accounting.
It paid to collect every tail. It cannot show an observed online speedup.
The live audit covers 16 purchases for uniform and sensitivity at seed 11,
including a common initial batch. Its step count is calculated from restored
ticks. The diagnostic's `wall_seconds` starts **after** acquisition and
includes evaluation. Time acquisition, fitting, I/O and evaluation separately
before comparing runtime. Distinguish replay checks from unique data.

## Statistical and nominal limits

**Resolve the weighting mismatch before interpreting effects.** The
generator allocates two thirds of stress keys to global loss and one
third to two legs. Calibration, raw success, regret and average duration
use empirical frequencies. The [paired helper](../../src/liteworld/campaign/statistics.py)
weights the two strata equally. In a synthetic panel with two global wins
and one two-leg tie I obtained 0.50 paired versus 0.667 raw. A gap or
even sign change is possible with correct data. Keep both estimands named,
report per-stratum rates, and match weights across rates, direct contrasts
and intervals. Use the scheduled mixture for a claim about that distribution.
Retain the original equal-stratum analysis as a distinct comparison.

Average differences within scenario over paired actors and seeds, then
resample whole keys within strata. Give per-actor and per-seed estimates
and discordant counts. The three draws share a pool. Intervals conditional
on them exclude new-pool and retraining variability. The 29 ridge settings
and six neural settings are exploratory. Neither the best point on a
budget curve nor a difference of separate intervals tests sampler superiority.
Require direct paired comparisons, including a deployable risk baseline
for the protocol's competitive claim. An oracle is a diagnostic only.

The chooser begins with **15 ticks of compulsory boost on every live
start**, including sham. Only release is learned. The engine schedules
start relative to the hidden fault. This provides no event detector or
abstention policy. Measure any loss of frozen success per nominal key
across actors and fits, raw tracking change, work and intervention ticks.
Even zero harmed keys out of 48 IID draws gives a one-sided 95% upper
bound of `1 − 0.05^(1/48) = 6.05%`. At least 149 independent zero-harm
keys would be needed to put this bound below 2%. A small observed mean
loss alone cannot establish nominal protection.

## Review decisions by audience

| Lens | Evidence worth retaining | Reason to withhold the stronger claim |
|---|---|---|
| CoRL | Physically reached, memory-preserving forks and a direct comparison of conditional acquisition rules. | Disagreement yield can be unrelated to improvement over 45. Show deployment gains on fresh pools at matched total cost before claiming better learning. |
| ICRA / IROS | Bounded correction on frozen exported gaits with unassisted scoring after release. | Synthetic motor gains, ideal sensing, scheduled starts and compulsory nominal edits leave physical detection, latency and safety open. The final-substep saturation proxy cannot establish substep torque exposure. |
| ICLR / NeurIPS | A falsifiable comparison with difficulty, diversity, progress and uniform sampling under a finite budget. | One pool, few exposed restorations, a myopic target and multiple exploratory comparisons cannot establish a general acquisition advantage. A fresh task and a costed online loop would test transfer. |
| Reproducibility | Deterministic scenarios, paired trajectories, digest checks and CPU-replayable snapshots. | The calibration lineage, onset field, membership checks, timing and weighting differences need explicit treatment before release. |

All three config digests match their calibration manifests. The recorded
`sim.py` digests for 211 and 221 match revisions `714a1dc` and `f6a9b0d`,
respectively. For 201 the manifest records
`eabd34243ba783e06f909a40fbc80f733701b5a5d1d3baa932749d1e389dd987`,
which matches neither committed version through this review. Preserve
that original digest, supply the exact source if available or label a
fresh replication separately. A resume currently skips existing JSON
then hashes the files it finds. Preserve independent original digests
and reject unexpected or incomplete pairs before accepting a resumed
bank. Keep the calibration summaries and failed gates with any release.
The [reproduction guide](REPRODUCE.md) describes the full pipeline. Only
its CPU tests and the isolated calibration checks above were run here.
