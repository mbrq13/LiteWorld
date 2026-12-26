# External review before fitting

**Recommendation at `106c23927d0093cb5e61a0618f581601c550c6a0` — hold fitting until the
PI records the gate decision, the action mapping and the collection and selection rules
below.** The design can test a pooled improvement for two fixed controllers on scheduled
disturbances. A passing primary result alone would leave open whether both controllers
benefit, whether explicit identity helps and whether nominal performance is preserved
throughout an episode.

I reviewed [the protocol](PROTOCOL.md), [schedule](SCHEDULE.md),
[contrasts](CONTRASTS.md), [physics](PHYSICS.md), [learning plan](LEARNING.md),
[research review](RESEARCH.md), the three CC modules and both CC test files. Line
references below are for that revision. I had no study outcomes. These are prospective
recommendations for the PI. Any amendment should record its timing and the splits
already seen.

## 1. Blockers before fitting

### Require a positive authorization record

[`screen.py`](../../src/liteworld/cc/screen.py) lines 224–257 enforce preflight and lock
levels, but `main` returns normally even when `passed` is false. `curves` reads only
column zero (165–186). The validation shards contain alternatives, but the command
computes neither a library pass nor a permitted bank. Successful process exit or an
existing validation file cannot authorize training.

Require a single decision binding the level lock, complete paired validation keys,
discrimination result, four separate library screens on those same keys and the ordered
union. Withhold fitting if the record is incomplete, fewer than two families lie in the
20–80% band, pooled early failure exceeds 10%, or no library passes. For each library
compare its full-horizon utility maximizer including no-op against no-op, with no-op
first on ties. Require both +5 percentage points (pp) or more in sustained success and a
strictly positive lower paired 95% bound on utility gain. Never admit a failed library
via a pooled union. Keep all six families and both gaits equally weighted, including
forced abstentions.

One calibration edge deserves an explicit disposition. With impulse levels in increasing
order, synthetic success counts `[30,16,3,1,0]` and early counts `[0,4,0,3,6]` out of
32, eligible neighbors 8 and 20 bracket 50%. Their midpoint 14 was already
early-ineligible. `expand` returns no extra level (198–221). Record this as an exhausted
attempt if encountered. Avoid choosing an alternative after seeing validation.

### Bind predictor columns to simulator actions

`screen.branches` stores columns in the supplied bank order. `learn.choose` returns a
**column**, while `Sim.run` indexes the **global** bank. For a hypothetical switch-only
pass the bank is `[0,12]`. Scores `[0,0.25]`, risks `[0.4,0.3]`, cap 0.5 and margin 0.2
yield column 1. Sending 1 directly executes `stop`. This would change the intervention
being evaluated.

Store ordered global indices and names with every shard, risk and utility checkpoint,
calibration and evaluation. Execute `bank[j]` at both probes and test a noncontiguous
subset plus a same-width permutation that must be rejected.
[`learn.py`](../../src/liteworld/cc/learn.py) lines 151–165 and 214–221 preserve or
check width only. The replay manifest (`screen.py` 113–150) lists the whole bank, hashes
task representations and `sim.py`, and omits the collection function. Bind the collector
version and roll-in weights and rule to any resumed collection. Otherwise use a fresh
root.

### Finish the decision rules

- Lock positive update counts for each stage, eligible rows (including whether training
  includes shams), seed and family weighting, pilot scoring at one or both probes, a
  total tie order including ties without `direct`, and the exact heuristic. The
  first-probe table can score a one-decision pilot. A two-decision pilot requires its
  own second histories.
- The promised ID-by-target contrast needs four fits. `learn.py` 22–65 and 118–127
  hard-wire `standard` to blind absolute return and default mixed-controller `direct` to
  ID-aware paired gain. Expose an independent ID mask before optimization and test all
  four cells, including after reload. Keep the same rows, seeds, updates and argmax
  rule. A conditioned risk filter or controller-specific threshold would reintroduce
  identity in a blind comparison. The pilot-selected system is a separate contrast.
- Preassign margin rows before reading outcomes. One simple option is one predetermined
  controller per key at tick 85 per fit, balanced within family, with the resulting rule
  fixed for both probes. This leaves second-probe calibration unverified. For separate
  downstream calibration, freeze the first rule and collect its histories on disjoint
  keys. `calibrate` (183–211) counts rows, has no key input and searches seven margins.
  The 2.5 standard-error penalty and 16-action minimum are heuristics. Counting each of
  eight selected rows twice meets the count without adding information.

## 2. The second probe inherits the first intervention

[`sim.py`](../../src/liteworld/cc/sim.py) lines 198–251 and 297–337 preserve integration
state, varied parameters, both mutable histories, executed residuals and score state.
The switch copies memory at entry and return. This is consistent with a continuously
observing incoming gait. The [simulation tests](../../tests/test_cc_sim.py) at 219–280
compare uninterrupted no-op, branch order, partial runs and a shadow actor. They do not
verify a collector's full second-probe labels or action mapping.

At 105 the ten inputs are 96–105. **Four rows come from the first maneuver**, which ran
at 85–99. The input at 100 also contains the executed action at 99. The acting gait's
five most recent inputs at 105 span 100–104. A 30-tick force beginning at 75–79 has zero
to four ticks left. Clearing memory, restoring the nominal branch or clearing the force
unconditionally changes the question.

There is a concrete distribution shift if static rows use only nominal prefixes. Lateral
and yaw commands are then identically zero. A first `left` or `right` creates four
lateral entries of ±1.30. With the 0.03 scale floor these become ±43.3 before clipping
to ±6 (`learn.py` 42–46, 125–127). The associated input weights would receive no
training signal from that channel. Report clipping, acceptance, saves and harms by probe
and preceding action, including abstention. Command OOD changes only the requested
speed. It cannot stand in for this shift.

**Acceptance test for the eventual collector.** Capture the causal history before
choosing at 85. Run to 105 under the selected global action, capture the new history
before choosing again, and branch from that checkpoint. Verify that its no-op
continuation agrees with the original first-action-only branch through 185, including
cost, fall, memory and state, in reversed branch order for both gaits. Check the
identity for realized choices `a,b` on every key.

```text
U(a,b) − U(0,0) = [U(a,0) − U(0,0)] + [U(a,b) − U(a,0)]
```

Compute the two brackets from separately logged branches so the shared term checks
replay consistency. The first label still disables later overrides. Relabeling the
second state does not optimize the first choice for a future intervention.
`screen.sample` records `early` yet branches unconditionally, and `branches` leaves the
simulator at the last endpoint (65–100). At each boundary force no-op after any prior
fall, including one caused by `a`. Retain the episode in unconditional results, exclude
unavailable choices from training and action frequencies, and continue the absorbing
rollout. An early fall already makes all successes zero and a spurious action costs
0.02. The evaluator knows substep clearance and past falls beyond the learner's inputs.
Describe that mask as a simulator convention.

## 3. Match deployment aggregation before collecting labels

The frozen tree supplies first-probe collection and a single-fit API. Equal final array
sizes and optimizer steps alone cannot establish equal sampling cost. A minimal paired
comparison would work as follows.

1. Divide training keys in advance into a common initial set and fresh collection keys.
   Freeze a seed-specific initial selector including its risk model and deployment rule,
   reserving independent calibration data for final rules. Charge the same initial data,
   selection and fits to both arms. Do not use hindsight to choose the first action.
2. On fresh keys give both arms the same first-probe branch tables. Save checkpoints at
   105 along those branches. Static adds second tables following no-op. Aggregation
   **replaces** those tables with ones following the frozen selector, including its
   abstentions. Before inspecting second outcomes, take equal reachable counts per
   family and controller in fixed key order, for example the smaller available count in
   each stratum. Report attrition and key overlap. Keep evaluation unconditional.
3. For a reachable first probe with `A` actions including no-op, the first table costs
   `850 + 1000 A` physics steps. Reusing its 105 checkpoint and already scored
   continuation adds `800 (A − 1)` steps per second table. Charge any rebuilt prefixes,
   repeated no-ops, discarded branches and extra roll-in or calibration work. Separate
   physical executions from reused labels and avoid summing `metrics()["steps"]` across
   branches, which recounts prefixes.
4. Match unique keys, rows by probe, candidate labels, executed steps and updates
   including preliminary, utility and risk fits. Record actual totals per arm and seed.
   If they differ, qualify the contrast. Report how often the collector changed the
   first action from nominal and how often the final policy disagrees with the
   collector. All abstentions give no deployment shift to learn from.

## 4. Limits on authority and physical interpretation

**Oracle headroom.** At one probe even the loose lower bound for successful utility is
`1 + 0.25 − 0.20 − 0.02 = 1.03`. An unsuccessful branch scores at most 0.25. With no-op
available the oracle never loses a success or utility. At 48 keys × 6 families × 2
controllers, +5 pp requires at least 29 saves on at least 15 independent keys. If a
family has k positive keys its bootstrap sample misses them with probability
`(1 − k/48)^48 ≤ exp(−k)`. Multiplying across families bounds the probability of missing
every positive key by `exp(−15) ≈ 3.1 × 10⁻⁷`. A positive lower utility percentile adds
almost no evidence of predictability.

Show each library's size, saved-key overlaps, per-gait and per-family baseline, early
losses, unconditional saves and reachable denominators. Pooled 50% could combine 100%
and 0%. Report winner changes, ties and full-horizon regret for the tick-135 choice. Its
window is 110–134 versus 160–184. A greedy second hindsight choice can miss superior
first actions. Neither diagnostic bounds all two-action sequences. On reachable matched
first states compare the selector to its within-gait action mix including no-op, using
`sum_a p(a) mean_i U_i(a)`. Keep this allocation diagnostic separate from closed-loop
gains.

**What counts as recovery.** The force duration, foot and plane friction change, point
mass at fixed velocity, motor gain loss and clearance above a lowered floor follow the
stated idealizations (`sim.py` 253–295). A mass step supplies co-moving mass. A gain
loss scales PD torque. Neither establishes impact physics or realistic torque
saturation. [Tests 67–194](../../tests/test_cc_sim.py) check 12 nominal ticks against
exports and intermediate perturbations on one diagnostic key. Before drawing physical
conclusions check actual torque extrema, contact coefficients at chosen extremes,
post-drop clearance, and finite state and monotonic simulation time through the full
tail. Residual limits alone do not bound motor effort.

The score (`sim.py` 292–295, 339–362) targets the original command, which prevents a
stop from redefining success. It rotates 3D velocity into the body frame and uses body
angular rate about z. A robot turned by 180° before the window and traveling backward in
world coordinates can track perfectly. At 30° pitch a vertical descent of 1 m/s alone
can contribute 0.5 m/s of apparent forward speed at a sample. The upright cosine is
still 0.866. These are properties of the locked metric. Report heading change,
horizontal progress, transient tracking loss and work alongside it where available. The
last half-second can include never-disrupted gaits and conceal earlier deviations. Work
and maximum tilt include motion after failure. Keep claims specific to terminal
body-frame tracking with survival.

## 5. Statistical decision and nominal protection

- For ID, average the paired success difference over three fits and both controllers
  within each key, then average keys within each family and weight the six families
  equally. The 3,456 paired differences share **576 independent keys**. Lock the
  bootstrap seed and percentile convention. Resample 96 whole keys per family 10,000
  times with all methods paired. Require a gain of at least +5 pp, a positive lower 95%
  bound, nonnegative means for both gaits and both sham limits together. A lower bound
  just above zero supports the sign more strongly than the magnitude. These intervals
  condition on the three fits and selected severities. Show seed spread, saves, harms
  and per-gait intervals. A +10 pp gain on one gait and zero on the other meets the
  point criterion. Claim improvement on each only with corresponding evidence.
- On 160 independent sham keys, count any paired success lost across either gait or any
  seed once per key. The exact one-sided 95% binomial upper bound is **1.855% for zero
  and 2.930% for one**. A single harmed key therefore fails the 2 pp gate even if
  another key improves. No pooling of seed replicates or extra draws after a miss.
- Lock how raw error changes are averaged over fits and controllers within key before
  taking the 95th percentile of bootstrap mean increases. A constant +0.05 m/s on one
  and zero on the other gives a pooled +0.025, below 0.03. Report each separately. A
  percentile bound can also miss a rare tail. For example, a +2.1 m/s key-level increase
  with probability 0.015 and zero otherwise has mean +0.0315, yet all 160 observations
  equal zero with probability `0.985^160 ≈ 8.9%`. Report the largest changes,
  intervention rate and transient sham costs. Treat a pass as meeting the prespecified
  simulated checks, with limited evidence about rare harm.
- Verify split disjointness and freeze all models, banks and rules before test access.
  Keep conservative static versus frozen primary even if aggregation, a pilot or OOD
  looks better. A source-only fit needs source-only preprocessing, tuning and
  calibration. If the common bank was selected on both gaits or `switch` invokes the
  target during collection, disclose that exposure and limit the transfer claim
  accordingly.

## Verification boundary

I ran the [synthetic learning tests](../../tests/test_cc_learn.py) and
`tests/test_cc_sim.py::test_public_banks` on one CPU thread. All 25 passed. I also
checked the subset mapping, expansion example and numerical bounds with synthetic inputs
and arithmetic. No simulation, fitting, GPU, experiment results or held-out data were
used. Physical fidelity, the actual authority gate, final budget equality and all
performance claims remain unverified.
