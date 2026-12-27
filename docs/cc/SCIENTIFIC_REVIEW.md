# LiteWorld v0 scientific review

**Verdict.** The static selective policy improved sustained recovery for CTS100
in this scheduled MuJoCo experiment. The prespecified joint criterion
**failed**. MoE-CTS137 had a slightly negative point estimate with a
confidence interval spanning zero. The data support neither a general
improvement claim nor a conclusion that MoE is unaffected.

This review covers the frozen study at `8082ab1`. It distinguishes the
[design review](REVIEW.md) and [response](RESPONSE.md) before validation,
the [fit audit](FIT_AUDIT.md) and the retrospective numerical checks below.
No model, severity, selection rule or evaluation key changed for this release.

## Evidence and protocol

| Stage | Evidence | Audit finding |
|---|---|---|
| Design | [Protocol](PROTOCOL.md), [schedule](SCHEDULE.md), [contrasts](CONTRASTS.md) | Repository commitments `2d80f05` and `fa0558e` precede calibration. They specify one primary comparison and a conjunctive decision rule. This is a local record without independent registration. |
| Calibration | [Curves](../../results/cc/calibration.csv), [levels](../../results/cc/levels.json) | The two actors each passed 32/32 preflight trials. Five severities per family and one expansion for five families reused the same 16 keys per family. The lock at `594aa21` retained all six families. |
| Simulation change | [Amendment](AMENDMENTS.md), [check](../../results/cc/amendment_check.json) | After numerical resets following falls, motor commands were disconnected one physics step after failure. Replaying 1,248 affected-block branches matched survival, success, return, onset and fall at both horizons. Retain failures in denominators and exclude the original blocks from analysis. |
| Validation | [Authority](../../results/cc/authority.json), [statistics](STATS.md) | 288 fresh keys, both actors. Force and actuator loss met the 20–80% discrimination band. Neither support nor friction induced a tracking failure. No pre-probe falls. Four library screens are exploratory, with no multiplicity correction. |
| Learning | [Fit plan](FITS.md), [deployment](../../results/cc/deployment.json), [registry](../../results/cc/registry.jsonl) | The two training halves have 480 distinct keys each, architecture selection 192 and margin calibration 576. Training halves are disjoint. Each calibration key supplies one nominal-history decision. Deployment freeze `2d885b7` preceded recorded test results. |

The split index, family and replicate determine each pseudorandom seed.
The key ranges and scaled command observations checked against the schedule.
Expansion reuses calibration draws intentionally. Different controllers share
a key's draws but can reach different physical states. Only branches **within**
a controller and probe share the complete initial state. Distinct pseudorandom
draws are the assumed independent sampling units. Disjoint identifiers alone
cannot prove independence or rule out unrecorded experiments.

## What the predictor estimates

The [simulator](../../src/liteworld/cc/sim.py) copies the integration state,
mutable model parameters, trial and score histories, last action and actor
memory. After the common prefix there are no new random draws. The target in
[learn.py](../../src/liteworld/cc/learn.py) is a **realized** difference
between a candidate and no-op on that state, each followed by the original
controller without another intervention. Squared loss on these labels targets
a conditional mean given ten input frames and controller code. Candidate
identity is an output column. The observation excludes full simulator state,
onset, key, true velocity and future outcomes. The fall mask and probe clock
are external. The predictor learns neither event detection nor the value of a
fully optimized action sequence.

The second probe uses the history actually reached by the first action.
The first branch with nominal continuation exactly matches the no-op branch
at the reached second probe across all eight recorded metrics. The two
realized local utility differences thus sum to the two-probe change. This
identity does not make the first prediction a forecast of both interventions.

**Horizon matters.** At validation, the utility-maximizing action in the
authorized bank changed on 139/576 controller trials between ticks 135
and 185. The short winner scored at 185 gained 0.02050 utility on average
versus 0.17176 for the full-horizon winner. The mean regret was 0.15126.
These endpoints use different last-25-tick windows. This comparison varies
both follow-up and the time at which tracking is measured. No alternate
continuation policy was randomly assigned. A claim that the matched tail
outperforms a deliberately mismatched tail would require that comparison.

The one-probe hindsight library screen found success gains of 10.24 pp
(command), 11.28 pp (joint), 10.24 pp (feedback) and 4.51 pp (switch).
Switch missed the five-point threshold. Allowing no-op and optimizing on
realized futures makes nonnegative oracle utility gain automatic. This
screen identifies opportunities. It gives no performance guarantee for a
history-based selector. The two-probe greedy diagnostic also omits action
sequences that a joint search could choose.

## Paired reconstruction

Run from the repository root with NumPy 1.26.4.

```bash
python scripts/cc_release_audit.py > /tmp/liteworld-effects.csv
```

The [independent reader](../../scripts/cc_release_audit.py) verifies the
[archive](../../results/cc/replay.zip) checksum, reconstructs the scheduled
key/controller order and joins reached second branches using the
[ID](../../results/cc/id_choices.json), [higher-speed](../../results/cc/ood_choices.json)
and [sham](../../results/cc/sham_choices.json) decision records. It verifies
branch equality, forced abstentions and the zero-action sham result. It
resamples key means directly and checks the published
[intervals](../../results/cc/intervals.json) to absolute tolerance 1e−12.
It neither imports the study's statistics routines nor repeats physics or
network training. For checkpoint-based decision replay see the
[reproduction guide](REPRODUCE.md).

For each key, average paired binary differences across three fits
(11, 29, 47) and the relevant controllers. Average key means within each
family, then weight families equally. The 10,000-draw percentile bootstrap
uses NumPy seed 9401, sorted families and keys, replacement within each
family and linear 2.5th and 97.5th percentiles. Preserve the entire set
of paired results per key. Neither the two probe times nor the three fits
supply independent trials. Intervals condition on the fitted models, selected
levels, command distributions and these two controllers. They omit
variation from training data, optimization, model selection and other
controller populations.

| Split | Keys | Frozen | Selective | Change in pp [95% interval] | Saves / losses across fits |
|---|---:|---:|---:|---:|---:|
| Main, pooled | 576 | 77.34% | 82.52% | +5.18 [3.94, 6.39] | 227 / 48 |
| Main, CTS100 | 576 | 68.23% | 78.88% | +10.65 [8.22, 13.02] | 221 / 37 |
| Main, MoE-CTS137 | 576 | 86.46% | 86.17% | −0.29 [−0.87, 0.29] | 6 / 11 |
| Faster, pooled | 288 | 66.49% | 70.95% | +4.46 [3.41, 5.44] | 85 / 8 |
| Faster, CTS100 | 288 | 48.96% | 57.87% | +8.91 [6.94, 10.76] | 82 / 5 |
| Faster, MoE-CTS137 | 288 | 84.03% | 84.03% | 0.00 [−0.69, 0.69] | 3 / 3 |
| Unperturbed, pooled | 160 | 100% | 100% | 0 observed | 0 / 0 |

The pooled main estimate is (227 − 48) / (576 × 2 × 3). Saves are changes
from failure to success on the composite endpoint, including recovery of
tracking without any fall. [Fit-specific gains](../../results/cc/seed.csv)
were +5.21, +4.95 and +5.38 pp. The [decision](../../results/cc/decision.json)
requires a point estimate of at least +5 pp and a positive lower bound.
The lower bound does **not** establish a gain of five points. The separate
requirement of a nonnegative point estimate for each controller failed.
Secondary comparisons and family intervals are descriptive, without
simultaneous coverage.

**Concentration.** On 96 main keys per family, CTS motor degradation
rose from 46.88% to 93.40% (+46.53 pp [35.76, 56.94]). Payload added
13.19 pp [4.17, 22.22]. These two CTS cells accounted for 134 and 38
of the 179 net gains across fits. MoE was at ceiling for both. All
controllers and fits achieved 100% in friction and support. A collapsed
bootstrap interval at a ceiling cannot establish zero population risk.
The [family records](../../results/cc/families.csv) include all six
conditions. The post hoc [attrition analysis](../../results/cc/attrition.csv)
found 48 distinct MoE first-probe opportunities and four first-probe
saves in 144 repeated evaluations. This is a different count from the
six final two-probe saves.

**Nominal behavior.** Both policies succeeded on all 320 unperturbed
controller trials. The selective rule abstained at 160 × 2 × 3 × 2 =
1,920 scheduled decisions. The exact one-sided 95% upper bound on the
probability of any success lost across controllers and fits in one new
sham key is 1 − 0.05^(1/160) = 1.855%. The paired error change was zero
throughout, making its empirical bootstrap upper bound zero. Both passed
the 2 pp and 0.03 m/s checks. An empirical distribution with no changes
cannot quantify unobserved error tails. The checks concern only short
episodes of clean simulated walking.

**Distribution shift.** Only the forward command changed, from 0.45–0.85
to 0.90–1.00 m/s, with 48 new keys per family. Faster CTS motor loss
contributed 82 net saves, exceeding the pooled net 77. CTS payload lost
four successes and sustained force lost one. MoE broke even. These results
do not establish transfer to new actuators, robots, controllers or terrains.

## Baselines, calibration and input scaling

- Frozen control is the exact no-op continuation. All two-probe rules use
  their own reached state and the same termination rule. The static and
  aggregate fits matched sample and update budgets. Aggregation relabeled
  states induced by an unthresholded pilot, which often disagreed with the
  deployed policy. Its selective result also changes the risk model and
  calibrated margin. It cannot isolate a single cause of the performance
  change.
- The [matched feedforward contrasts](../../results/cc/contrasts.csv)
  use the same keys, rows, seeds and argmax rule. Adding explicit ID to
  paired regression changed success by −0.81 pp [−1.50, −0.14] on the
  main set and +0.17 [−0.93, 1.33] at higher speed. With ID masked,
  paired targets versus absolute returns gave +1.74 pp [0.67, 2.84] on
  the main set. History can encode the controller implicitly. No matched
  ID ablation of the final recurrent selector establishes an independent
  benefit of its ID input. Source-only fits also share bank and architecture
  selection informed by both controllers.
- Candidate risk alone uses the same static failure estimates and takes the
  minimum over all candidates. On the main set it acted at 75.39% of
  reachable decisions versus 9.68% (665/6,867) for selective control.
  The exploratory [selective minus risk contrast](../../results/cc/selective_vs_risk.csv)
  was −0.61 pp [−1.82, 0.58] on main and −2.84 pp [−4.40, −1.27] at
  higher speed. The 0.02 action charge accounts for about 0.0261 of
  the 0.0248 mean utility advantage on main. Interpretation depends on
  the cost of an override. Abstention does not establish safety or better
  recovery than the risk baseline.
- The predictor fits training moments before clipping. Ten of 2,736 unique
  second-probe training histories exceeded 100 in absolute value, all
  failed MoE impulse histories. Passive physics after failure still allowed
  the actor to update its previous-action input. The maximum was about
  2.97 million. The static training set retained 15 failed rows of 1,920.
  Standard deviations of the 12 previous-action channels were 181–3,870
  versus 0.71–1.86 on reachable rows. This compresses typical values.
  [Sensitivity diagnostics](../../results/cc/memory.csv) and the
  [checkpoint audit](FIT_AUDIT.md) do not determine the effect on
  recovery. A normalization change would require a fresh test.

## Official RoboGauge Stress and scope

The two [controller exports](CONTROLLERS.md) use the same five-frame
memory convention, actuator interface and identity input normalization.
This actor preprocessing is distinct from the learned selector's input
scaling. Other public exports have different weights, history layouts or
gains. Neither a filename score nor a publisher's result for a different
checkpoint identifies the measured baseline.

The [Stress verifier](../../scripts/cc_stress_verify.py) reaggregated
2,381 saved seed records and reproduced the [126 cells](../../results/cc/gauge/stress.csv)
byte-for-byte as CSV. The exact native `benchmark_score` fields were
[0.5539349206349206 for CTS100](../../results/cc/gauge/experiments/stress01/cts100/stress_benchmark_results.yaml)
and [0.6734317460317462 for MoE-CTS137](../../results/cc/gauge/experiments/stress01/moe137/stress_benchmark_results.yaml).
These are local runs of the official RoboGauge 1.1.9 Stress protocol
for **frozen controllers only**. No official LiteWorld score exists in
this evidence. The training and recovery benchmark uses a separate
MuJoCo version, clean observations, zero delay, scheduled probes and a
different endpoint.

The [Stress audit](STRESS.md) retains two failed searches per policy,
upstream exception handling and contact warnings. Non-flat cells can
be scored at different attained levels. The explicit level term accounts
for about 0.11857 of the 0.11950 score difference. This comparison cannot
isolate tracking quality at matched difficulty. Reaggregation checks
arithmetic and coverage from recorded metrics, without reconstructing
every simulated sensor stream. In the internal task, inactive actuator
limit flags, large perturbations, body-relative tracking and short
follow-up further restrict interpretation. No physical-robot validation
was performed.

## Cross-review and release decisions

The authoring and review work was divided among Codex agents. These are internal checks of an independent technical report. There was no external peer review.

| Responsibility | Cross-check and resolution |
|---|---|
| Formulation and methodology | The report author compared the physics and learning routines with the protocol. The statistical reviewer verified the shared intermediate outcome, and the simulation reviewer checked the actor history and 15-tick release. The predictor pools two remaining horizons without an explicit clock input. |
| Statistics and protocol | The independent reader reconstructed selections from archived rows. The engineering check replayed the trained models, and the article uses key-level intervals conditional on the fits. An observed change of zero at a ceiling is descriptive. |
| Baselines and normalization | Statistics and engineering separately verified upstream Stress aggregation. The locked selector still uses moments from failed histories. The simulator's actor normalizers remain separate. No post-test refit was made. |
| Literature and writing | The author examined the [presentation references](EDITORIAL.md). The independent citation check covered eight DOI and seven arXiv records against the [bibliography](../../paper/references.bib). [Li](https://arxiv.org/abs/2607.21867) and [RESCUE](https://arxiv.org/abs/2610.13516) preclude a broad priority claim for matched interventions. The contribution is the controlled empirical comparison and released evidence. |
| Simulation and visualization | The demo implementation and statistical reviewers identified an aspect-ratio problem in an early crop. The [figure script](../../scripts/cc_paper.py) now bounds the crop to the source frame. The clearance trace resolves a low-height failure without implying a rollover. The [case list](DEMO.md) includes a harmful override. |
| Repository and reproduction | An independent clean Linux CPU installation matched the archived predictions, all four synchronized demo pairs, 218 live episode checks and the 126-cell Stress table. The prepared and clean test environments each passed 150 tests with historical fixtures. Checkpoints and branches were reused without new fitting. |

The byline follows the author's instruction and the public name on the repository owner's profile. No institutional relationship was inferred from upstream research. The review could not establish that changing preprocessing or the continuation policy would improve outcomes. Those questions require new data.
