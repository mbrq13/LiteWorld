# Independent review of the early push experiment

**The timing result reproduces. The learner did not capture the gain.**
On 32 paired sustained-force scenarios,
moving one correction opportunity 160 ms earlier made three additional
CTS100 failures and four additional MoE-CTS137 failures recoverable in
hindsight. Only six independent scenarios account for all seven changes.
On 48 fresh force-validation keys, the paired learner changed recovery
by −0.35 percentage points [−4.51, +3.82] versus frozen control.

## Timing evidence

I read `runs/cda/timing/trials.csv` and all 16 local branch shards without
calling the campaign analyzer or rerunning the simulator. The CSV and
summary were byte-identical to the [archived trials](../../results/cda/timing_trials.csv)
and [summary](../../results/cda/timing.json) at `ea9901a`. The timing design
was recorded in `98b675f` and queued in `399c0d6`. The
[registry](../../results/cda/registry.jsonl) records the job starting at
14:21:27 UTC on 27 December 2026 and completing at 14:28:20 UTC.

I checked the exact product of 32 keys on split 112, two controllers and
probes 82 and 90. All 128 unique rows matched the shards, including
perturbation (185 N for 30 ticks), early failure, no-op success and best
success over the fixed bank. The 127 live probes each had the same 12
ordered choices including no-op. The remaining probe had only no-op.
All 1,525 branches had finite scores and 2,050 physics steps. The command
and onset matched the PCG64 draws. All overlapping input frames and *all
fields* of each no-op continuation were identical across probe times.
The only failure before a probe occurred on MoE at tick 88. That key
also failed under every tick-82 action, so it contributed zero to the
timing difference. Both opportunities occurred during the push.

| Controller | Frozen successes | Saves at 82 | Saves at 90 | Saved at both | Only at 82 / only at 90 | Change, pp [95% bootstrap interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CTS100 | 19/32 | 12 | 9 | 9 | 3 / 0 | +9.375 [0, 21.875] |
| MoE-CTS137 | 21/32 | 9 | 5 | 5 | 4 / 0 | +12.500 [3.125, 25.000] |

For each key, subtract frozen success from the maximum tick-205 success
at each probe. Subtract the tick-90 gain from the tick-82 gain, retaining
all keys. I sorted keys, drew a 10,000 × 32 index matrix with NumPy 1.26.4
`default_rng(9401).integers(32, size=(10000, 32))` and took linear 2.5th
and 97.5th percentiles of the paired sample means. Both reported intervals
matched exactly. As a descriptive check, averaging controllers **within**
each key first gives +10.94 pp [3.13, 20.31]. Five keys changed on one
controller and one key on both. Treating the 64 controller trials as
independent would lose that dependence.

**Small-sample caution.** The observed data contain no late-only saves.
The percentile bootstrap cannot create one. As a sensitivity check under
equal marginal success, the exact two-sided McNemar probabilities are
2 × (1/2)³ = 0.25 for CTS and 2 × (1/2)⁴ = 0.125 for MoE. Neither
controller independently clears a 5% exact test. The positive MoE
bootstrap lower endpoint depends on the interval method. These exploratory
tests do not change the locked campaign gates. With the endpoint fixed,
earlier action also changes the remaining force exposure during the
maneuver and the time available for the frozen controller to recover.
The contrast cannot separate these mechanisms.

## Early-force pilot at `558b7e2`

The [decision log](DECISIONS.md) records that the timing result motivated
this narrower experiment. The [pilot](../../src/liteworld/campaign/early_force.py)
and its [queue](../../configs/cda_early_force_queue.json) were committed at
14:29:35 UTC, the same second as the logged start. Git timestamps alone
cannot order events within that second. The lock predates the first
observed shard. The pilot estimates performance at tick 82 on a new force
mixture. It contains no learned tick-90 arm and cannot establish a learned
benefit from moving the probe earlier.

- **Sampling.** Splits 115 and 116 respectively allocate fitting and
  validation. Each has 48 force keys, 16 per level at 170, 185 and 200 N,
  and 32 sham keys at offset 10,000. The same keys drive both actors.
  The schedule uses one tick-82 probe, the capped fixed bank and the
  original tick-205 endpoint. Seven arms include three learned objectives,
  frozen control, a training-selected constant, a randomized control and
  privileged hindsight.
- **Information available at inference.** The validation table is loaded
  before fitting so the code can evaluate the controls. Tracing
  [the shared helpers](../../src/liteworld/campaign/pilot.py) and
  [model](../../src/liteworld/campaign/learning.py) shows no path from its
  branch outcomes to fitting, normalization, the constant or thresholds.
  All three models train on reachable split-115 force histories for 320
  updates at each of seeds 11, 29 and 47. The behavior encoder uses ten
  45-channel frames including previous executed actions and zeroes the ID
  channel. The simulator masks probes after failure. Only the oracle uses
  the future to choose actions.
- **Calibration.** Each cutoff is the maximum of zero, the training sham
  maximum score and the higher empirical 70th percentile of reachable
  training force maxima. Selection requires a strict exceedance. This
  ensures zero corrections on training sham. Fitted force histories double
  as calibration histories, so training coverage is an in-sample quantity.
  A common 30% target does not ensure equal validation intervention rates.
  Compare observed coverage alongside success.
- **Comparator amendment.** At `558b7e2`, `random_match` used the validation sham flag
  and controller to choose a training frequency distribution. This gave
  the random arm access to the perturbation stratum at decision time,
  including guaranteed abstention on sham. Before the restart, `f8962b9`
  changed the shared helper to sample the same controller-specific
  training force frequencies on all live validation episodes. This
  removes the privileged input. Its draws need not match the realized
  validation frequencies. The learned arms never see that flag.
- **Sampling uncertainty.** Keep all fits and controllers together under
  each key. The three fits share scenarios and labeling. The shared helper
  resamples the entire force family, allowing severity proportions to vary.
  A stratified sensitivity check can hold the 16/16/16 allocation fixed.
  Even with zero harmed sham keys, the exact one-sided 95% upper bound is
  1 − 0.05^(1/32) = 8.94%. The pilot cannot establish the 2% nominal
  noninferiority requirement.

## Pilot replay on split 116

I read the nine saved checkpoints on CPU and rebuilt the GRU forward
pass, training cutoffs and branch choices independently. The normalization
buffers exactly matched the 96 split-115 force histories. The best training
constant was `crouch` with 61/96 successes versus 53/96 for no-op. I checked
all 3,360 rows in `runs/cda/early-force/decisions.csv` against the corresponding
saved branches, including the corrected randomized comparator from
`f8962b9`. All actions, outcomes and reported recovery intervals matched.
The randomized arm intervened on 39/192 repeated sham trials, ruling out
the original sham-stratified rule in this run. I did not refit the models.

| Validation arm | Recovery | Intervened | Change vs frozen, pp [paired 95% interval] |
| --- | ---: | ---: | ---: |
| Frozen | 50.00% | 0% | Reference |
| Constant crouch | 44.79% | 100% | −5.21 [−19.79, +8.33] |
| Paired success | 49.65% | 14.58% | −0.35 [−4.51, +3.82] |
| Candidate risk | 49.65% | 7.64% | −0.35 [−3.47, +2.43] |
| Absolute success | 49.31% | 10.76% | −0.69 [−2.78, +1.39] |
| Randomized allocation | 53.13% | 19.10% | +3.13 [−0.35, +6.60] |
| Hindsight | 92.71% | 44.79% | +42.71 [+32.29, +53.13] |

These are unconditional force outcomes. The paired model saved 11 and
lost 12 successes in 288 repeated outcomes. Its effects were +1.39 pp
[−2.08, +4.86] on CTS and −2.08 pp [−9.72, +4.86] on MoE. Pooled effects
for seeds 11, 29 and 47 were +2.08, −2.08 and −1.04 pp. Paired minus
risk was 0.00 pp [−4.17, +3.47], paired minus randomized allocation was
−3.47 pp [−7.99, +1.04], and paired minus constant was +4.86 pp
[−7.29, +17.01]. Equal aggregate success against risk masks 13 saves and
13 losses. The intervention rates differ, so these results cannot isolate
allocation quality at matched coverage.

I averaged within key over fits and controllers before resampling 48 whole
keys as in the timing check. Drawing 16 within each severity instead,
in increasing order with the same RNG seed, gave the same pooled
paired-minus-frozen bounds. All arms recorded zero harmed sham keys.
The paired learner abstained throughout validation sham and had zero
paired error increase. Neither the pilot's force outcomes nor its nominal
sample size support a positive campaign verdict.

## Split isolation and replay limits

The [timing collector](../../src/liteworld/campaign/timing.py) uses only
split 112. The early-force collector and scorer address only splits 115
and 116. These are disjoint from the four-family development panel, the
historical tests and the [reserved final splits](protocol.md). I inspected
the schedules, registry and designated development artifacts only. I found
no final-split job or evidence of final-data use in those paths and did
not generate or inspect any final keys. This review cannot certify access
outside the inspected code and logs.

The first early-force process exited with code −15 after 33 shards.
The resumed job started at 14:44:35 UTC and supplied the remaining seven.
I independently reconstructed both split schedules. All 40 files contained
exactly eight expected rows each, with matching IDs, family, severity,
command, onset, finite 10 × 45 histories and 12 ordered branches.
All 320 controller trials reached the probe, yielding 3,840 continuations.
There were no extra shards, omissions or duplicates.

The early-force collector validates new shards but skips existing ones.
The loader reads files by glob,
the panel manifest is inferred from observed rows, and a checkpoint
with a matching filename can be reused without a training-data digest.
A missing whole key or stale extra shard could evade those checks.
The general four-family pilot's new verification path is separate from
the early-force entry point. Bind the ordered action bank, code, shard digests and model
digests to the run for later replay.

| Audited artifact | SHA-256 |
| --- | --- |
| Timing CSV | `86a5d44cda2e30e7e0bf79f1ffc147968a89390cb126118620fdf9d1e7f5a764` |
| Timing JSON | `438ea32133b414a6e0a97c3b80c1ee45b22e32cf77aa0f88135a94fa0cfbe150` |
| Concatenated timing shards, lexicographic filename order | `3d942121e3330034ebe34211af66e80c66558c11a329604a2784c14841c23d62` |
| Early-force shards, concatenated by split then lexicographic filename | `51a4f172a05483191422d77af050e460384b60a17b3e2f8ad4fb9b1127b4ded8` |
| Early-force decisions CSV | `3f4e9356e9b470bdeebf6112653ae979b5fcaed3ae13e63c3d8502139be63bda` |
| Early-force results JSON | `2d2a534b9fee706ed6ba038843524fc78aa805f4a666a9836cbf588cae92ab82` |
