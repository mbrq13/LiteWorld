# Counterfactual Reset Learning — independent design review

**Decision at `9862e7a` — run a development test only.** The defensible
question is whether spending a fixed simulation budget on continuations
from selected training states improves a policy **from ordinary episode
starts**, relative to spending that budget on simpler samplers. The main
threat is paying for many outcomes to find a few useful states, then
measuring performance on those same states. Keep CDA splits **109–111
reserved**, including for smoke tests, sizing, curriculum design and
negative controls. Use a new disjoint namespace throughout.

I treat a reset as a training-time restore of a reachable, pre-failure
checkpoint. This is a design review against the released code and data.
The recommendations below are prospective. I checked archive digests
and counted archived outcomes on CPU. I ran no new simulation or training
and inspected no reserved data. There is no evaluated reset learner at
this revision.

## What carries over

| Prior evidence | Consequence for the new experiment |
|---|---|
| [Historical CC](../cda/initial_review.md) gained 5.18 percentage points pooled on 576 keys, +10.65 on CTS100 and −0.29 on MoE-CTS137. The joint gate failed. | Reuse the paired evaluation logic. Two scheduled decisions, inactive torque limits, different disturbances and an earlier endpoint make those gains unsuitable as expected reset effects. |
| [Capped authority](../cda/authority_outcomes_review.md) found 63 and 52 additional successes in hindsight per 256 keys with the fixed bank. | These are maxima over one action library at one time under a fixed continuation. Changing the executor, probe, horizon or tail changes which states are recoverable. A trained policy can also reach different states. |
| [CDA validation](../cda/pilot_outcomes_review.md) on 128 keys gave paired minus frozen +0.78 points [−0.65, 2.34] and paired minus candidate risk −1.30 [−3.52, 0.78]. Across 768 repeated outcomes per method I counted 510 successes for paired, 504 for frozen and 520 for risk. Paired and risk acted 77 and 120 times. | Preserve that failed gate. Risk remains a serious comparator. Equal requested coverage does not give equal realized intervention rates. These data cannot establish a ranking of reset samplers. |
| [Earlier force probe](../cda/timing_review.md) added four MoE oracle rescues in 32 keys. The two-sided exact paired test gave 0.125. The [continuous residual pilot](../cda/residual_rl.md) broke even on 48 other keys. | Moving the probe changes phase, observations, force remaining and recovery time together. Neither result isolates a curriculum effect or rules out a stronger learner. |

## How much signal could a reset find?

I counted **controller–scenario rows**, once each, in the archived capped
pilot. Each live row has no-op and eleven alternatives at tick 90. A rescue
is a no-op failure with at least one successful alternative. A possible
harm is a no-op success with at least one failing alternative. Both depend
on the bank. An early fall has only no-op. These are mutually exclusive
categories at tick 205, before any learned action selection.

| Perturbed split | Independent keys | Early fall | Live, all fail | Rescue possible | Harm possible | All succeed |
|---|---:|---:|---:|---:|---:|---:|
| Train 104 | 192 | 2 | 58 | 76 | 98 | 150 |
| Validation 107 | 128 | 2 | 35 | 51 | 61 | 107 |

### Where reset priorities can go wrong

* **Failure mining.** Of 134 live training failures, 58 had no successful
  option. Sampling only failures misses all 98 histories where restraint
  matters. A score based on any outcome disagreement also rewards states
  where only damage is possible. Report both directions and the no-op rate.
* **Short rollouts.** Using the same rescue definition at tick 145 flags
  32 training rows. Only 18 of the 76 full-horizon rescue rows are among
  them, even allowing different rescuing actions. It flags zero of 31
  force rescues. Validate any cheap proxy against independent full tails.
* **Mixture artifacts.** In the [authority table](../../results/cda/authority_by_level.csv),
  CTS motor-loss recovery of 31/64 pools 31/32 at 45% loss and 0/32 at
  60% loss. The latter still admits 12 fixed-bank rescues. Conversely,
  friction validation gave 64/64 frozen successes across actors with ten
  possible harms. Show each actor × family × severity, including early
  falls, saturation and unresponsive cells. A middling pooled success
  rate alone says little about useful decisions.

### How much does exhaustive branching buy?

Suppose every live training row gets no-op plus `k` uniformly sampled
distinct alternatives. If `m` of eleven alternatives flip the no-op
outcome, the chance of seeing a flip is
`1 − choose(11 − m, k) / choose(11, k)`. Summing over no-op failures
gives the expected number of distinct rows where a rescue is discovered.
This is exact for the archived finite bank. It gives no estimate of
learned performance.

| k | Expected rescue rows found | Physics substeps | Rescue rows per million substeps |
|---:|---:|---:|---:|
| 1 | 24.64 | 1,226,500 | 20.09 |
| 2 | 38.67 | 1,665,800 | 23.22 |
| 4 | 54.72 | 2,544,400 | 21.51 |
| 8 | 69.94 | 4,301,600 | 16.26 |
| 11 | 76.00 | 5,619,500 | 13.52 |

The hypothetical cost is `382 × 10 × (90 + 115 × (1 + k)) + 2 × 2050`.
Each live prefix runs once. The two early failures continue passively.
The [collector](../../src/liteworld/campaign/authority.py) also reruns an
uninterrupted check on the first draw of each shard. The table excludes
those checks, restoration overhead and all learning costs. Summing the
[simulator](../../src/liteworld/cc/sim.py)'s cumulative `steps` over
siblings would repeatedly charge the prefix. Conversely, counting only
accepted resets would make screening free. With a finite pool, saved
substeps may buy no new independent histories. The table motivates a
control with few branches per state. It cannot select an optimal `k`
for a new task.

## Conditions for an interpretable test

### 1. Freeze a benchmark independently of the sampler

Write down which policy learns, who generates prefixes, which actions
or policy draws are tried, how long they run, and which policy finishes
each tail. Specify whether the score targets signed improvement, outcome
dispersion or learning progress. Log the behavior-policy version and age
of every checkpoint. A fixed one-decision selector with counterfactual
labels tests data allocation. Claim sequential policy improvement only
after evaluating a policy that changes its own future state distribution.

For a continuity test use the [capped interface](../../src/liteworld/campaign/physics.py),
[scenario draws](../../src/liteworld/campaign/screen.py) and both frozen
actors. Pair commands, disturbance onsets and bearings across methods.
Run a fresh calibration sweep and lock common levels, mixture weights,
timing, action limits and a separate sham panel before development
validation. Include healthy and mild cases even if a sampler prefers
severe ones. A controller-specific difficulty schedule defines a different
target. Use a separate held-out shift such as changed timing or combined
faults for generalization. Keep the scoring command fixed.

One concrete discrimination screen, borrowed from [CDA](../cda/DECISIONS.md),
requires at least two families per actor at 20–80% frozen success and
at most 10% pre-probe failure. Also inspect within-level intervention
effects and the mass of reachable states under **each** method. If a
proposed bank cannot supply a scientifically meaningful gain even with
hindsight on independent development draws, stop that design. Report
the failed screen. A new library or distribution requires a new screen.

Evaluate from tick zero with no training-state restore, rewind, privileged
trigger or retry. For a CDA-compatible endpoint require survival through
tick 205 and sustained tracking over the last 25 ticks at 50 Hz. Use the
[original thresholds](../cc/PHYSICS.md) for clearance, upright cosine,
planar error and yaw. Count all predecision falls as failures. Keep
[failure absorbing](../cc/AMENDMENTS.md). Report saves, losses, activity,
raw tracking error, forward progress, work and post-release persistence.
Body-frame tracking alone can hide drift. Waiting for a known probe
supports scheduled correction only. Test jitter, missing events, delay
and noisy sensing before claiming autonomous recovery.

### 2. Separate the causes of any gain

At the same training budget and deployment interface, include ordinary
starts, uniform reachable resets, a simple failure/near-failure or
intermediate-difficulty curriculum, and the proposed sampler. Include
unmodified control and a strong action-conditioned risk or equivalent
policy baseline. Give competitors equal search allowances. Hold policy,
observations, updates, reward, horizon and exploration fixed where the
contrast concerns sampling. Report departures explicitly.

**Check for a disguised difficulty heuristic.** If the priority is the
fraction of unordered pairs with different binary outcomes, then for
`n ≥ 2` branches with success fraction `p`, the priority equals
`2 n p (1 − p) / (n − 1)`. With fixed `n`, this ranks states exactly
by closeness to 50% success. No action labels enter. Show what extra
information a proposed score uses, compare against this calculation on
the same draws, and test whether its ranking predicts improvement after
a fixed number of updates on fresh rollouts. Resampling the same action
under independent noise can generate disagreement with no action effect.

| Alternative explanation | Discriminating comparison |
|---|---|
| Shorter prefixes buy more practice. | Compare uniform resets with ordinary starts at equal total physics cost. Also compare equal learner transitions. A win only on the first axis supports a throughput explanation. |
| Extra branch labels teach the policy. | Cross uniform versus prioritized sampling with and without branch labels in the learner. Give the uniform arm access to the same probe budget. Keep a cheap uniform arm that spends those steps on practice instead. |
| The score detects severity, timing or stochasticity. | Shuffle scores within actor, severity and time bins. Repeat identical actions with paired exogenous randomness and check fresh alternative outcomes on a separate draw. High variation across noise draws alone need not be controllable. |
| Priorities identify useful states but distort the objective. | Log selection probabilities, distinct roots, reuse and concentration. Mix in ordinary starts. Compare unweighted training with an appropriate sampling correction where support exists. Weighting cannot recover omitted states or correct arbitrary off-policy trajectories. |
| The gain comes from acting more often. | Lock thresholds on disjoint calibration keys. Report realized coverage, saves and harms against frequency-matched random actions and selective risk. Measure regret on independent tails alongside closed-loop recovery. |

Charge all prefix generation, rejected proposals, branch probes, retries,
policy refreshes, failed episodes, additional rollouts and training data
used to fit a priority estimator. Distinguish one-time shared data costs
from per-run costs. Give each method its standalone bill. Publish actual
substeps, unique parent episodes, accepted resets, updates, CPU time,
wall time, memory, storage and separate tuning and evaluation bills.
Plot ordinary-start return against cumulative training cost at frozen
checkpoints. Preselect the primary budget. Warm-starting from a free
exhaustive archive supports only an incremental offline-cost claim.

### 3. Try to break isolation and replay

* Split **before** generating trajectories. Assign the parent scenario,
  all its times, controller variants, sibling branches, duplicated
  prefixes and descendants to one partition. Use independent RNG streams
  for scenarios, actions, exogenous noise and optimization. Hash draws
  and histories to detect collisions. Identical routine reset frames
  alone do not imply duplicate episodes.
* Keep prior tests descriptive. Separate new fitting, selection, threshold
  calibration, validation and one-shot test manifests. Fit normalizers,
  priorities, reset buffers and early stopping on permitted data only.
  Block test reads during training and disable buffer writes and online
  adaptation during evaluation unless separately specified. Never infer
  membership from the files that happen to exist.
* A training sampler may use simulator labels if declared and charged.
  Hide keys, file ordering, severity, family, sham flag, event time,
  future outcomes and reset provenance from deployable decisions. Vary
  hidden metadata while keeping public history fixed and require unchanged
  actions. A countdown or recurrent state cleared only at selected resets
  can also leak the training intervention.
* Restore integration state, mutable model arrays, forces, clocks, scoring
  history, actual prior actions, actor memory and any added noise, delay,
  filter or RNG state. The [existing snapshot](../../src/liteworld/cc/sim.py)
  handles the original deterministic interface. Actor history is absent
  from `state_dict`. For updated recurrent weights specify burn-in from
  causal history or regeneration. Do not silently reuse stale hidden state.
  Check uninterrupted versus restored no-op, repeated and permuted
  branches, fresh-process replay, event boundaries and active corrections.
  Abort on invalid clocks, nonfinite values or unaccounted resets.

### 4. Make the inference match the claim

For fixed fitted policies, pair methods on the same independent evaluation
scenario. Average differences across paired fits and actors **within**
key for the pooled estimate. Preserve actor contrasts. Resample complete
keys within locked strata at the target weights, keeping correlated levels
together. Branches, probes, frames and repeated fits on a key add no
independent scenarios. Report discordant counts and use exact paired
sensitivity checks for sparse binary comparisons. A zero-width bootstrap
interval with no observed events cannot establish zero risk.

For a claim about the **training algorithm**, repeat the entire acquisition
and fit with independent training seeds and pools. Pair runs across methods
where possible. Report individual runs and uncertainty across runs as well
as key-conditional intervals. For a shared test panel, resample training
runs and test keys as crossed units, preserving the pairings. Three fits
on one archive give little evidence about recollection. Two related
controllers cannot support population-level inference across robots.

Lock the strongest deployable comparator on selection data, a minimum
useful effect, actor-specific harm limits, sham margins, stopping rule and
one primary budget before testing. Size for the direct paired contrast
using development discordance and between-run variability. For example,
20% discordance across 128 independent binary pairs gives an approximate
95% half-width of 7.75 points near zero. Zero harmed keys in 64 IID sham
trials still permits 4.57% harm at the one-sided 95% bound. Count a key
once if any paired fit or actor loses a frozen success. Report all failed
criteria. Treat exploratory budgets and subgroups as descriptive.

## Review and release bar

* **CoRL.** The strongest case would connect a measurable property of
  training states to new closed-loop behavior, including a negative
  control where the proposed signal should fail. A gallery of rescues or
  a better predictor leaves the learning question unresolved.
* **ICRA / IROS.** Show delivered torque, clipping, contact and slip,
  recovery after support ends, latency against the 20 ms control period,
  and tolerance to realistic sensing and timing errors. Keep claims in
  simulation absent hardware evidence. An unexplained simulator reset
  or action outside the stated interface invalidates the comparison.
* **ICLR / NeurIPS.** Demonstrate an advantage over inexpensive curricula,
  matched branch supervision and uniform replay across independent runs.
  For a general sampling claim add a materially different task or dynamics
  regime. Separate improved coverage, changed objective and computational
  savings. A one-bank Go2 result supports a narrower empirical claim.
* **Reproducibility.** Freeze code, environment, assets, split generator,
  random streams, policy versions and configuration digests. Record every
  attempted arm, parent–child link, priority, action, endpoint, rejection,
  cost and checkpoint hash. Validate exact expected membership on resume.
  Supply a small CPU fixture, trajectory parity tests, a clean-room
  aggregate rebuild and a signed decision record. A static branch table
  can replay listed choices only. New actions require a simulator.
* **Benchmark scope.** A local reset suite is separate from [native
  RoboGauge Stress](../cc/STRESS.md). Only the frozen exports have the
  cited native scores. A wrapper needs its own unmodified evaluator run
  including goal logic, search, noise, delays, resets and all cells.
  Keep future evaluation roots inaccessible to method development.
  Published roots become replay fixtures. Rotate them for future blind
  claims and log submissions. Follow the [asset inventory](../THIRD_PARTY.md):
  keep upstream actors and meshes out of bundles, pin fetches and hashes,
  and document terms separately for new code, data and models. The
  [CDA checkpoint notice](../../results/cda/CHECKPOINT_LICENSE.txt)
  covers that archive only. The repository has no general project license.

## Reproduce the archive diagnostic

From the repository root, check `sha256sum -c results/cda/development.sha256`.
Run the following with Python 3.10 or later. It reads only the archived
training and validation shards named in their verification manifests.
The last column is expected rescue rows per million physics substeps.

```python
from collections import Counter
from hashlib import sha256
from math import comb
import json
import zipfile

with zipfile.ZipFile("results/cda/development_replay.zip") as z:
    for stage in ("train", "validation"):
        folder = f"pilot/{stage}/"
        manifest = json.loads(z.read(folder + "verified.json"))
        counts, hits, seen = Counter(), Counter(), set()
        for name, digest in manifest["shards"].items():
            raw = z.read(folder + name)
            assert sha256(raw).hexdigest() == digest
            for r in json.loads(raw):
                identity = (r["controller"], r["key"])
                assert identity not in seen
                seen.add(identity)
                if r["family"] == "sham":
                    continue
                b = r["branches"]
                assert b[0]["action"] == "noop"
                y = [a["success"] for a in b]
                s = [a["short_success"] for a in b]
                if r["early"]:
                    assert y == [0]
                    counts["early"] += 1
                    continue
                assert len(y) == 12
                counts["live"] += 1
                counts["all_fail"] += 1 - max(y)
                counts["all_succeed"] += min(y)
                counts["harm"] += y[0] - min(y)
                counts["rescue"] += max(y) - y[0]
                counts["short"] += max(s) - s[0]
                counts["both"] += (max(s) - s[0]) * (max(y) - y[0])
                if not y[0]:
                    for k in (1, 2, 4, 8, 11):
                        hits[k] += 1 - comb(11 - sum(y), k) / comb(11, k)
        assert len(seen) == manifest["n"]
        print(stage, counts)
        for k, found in hits.items():
            steps = 10 * (90 + 115 * (1 + k)) * counts["live"] + 2050 * counts["early"]
            print(k, round(found, 2), steps, round(1e6 * found / steps, 2))
```
