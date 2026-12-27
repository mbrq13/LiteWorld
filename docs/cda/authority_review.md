# Independent review of the capped authority screen

**Outcome-blind at `d32c2ba`.** I found the physics and long-pulse execution suitable for a
one-probe hindsight comparison. **Require an independent panel check before accepting a gate
or authorizing fitting.** I did not inspect split 103 outcomes. All checks used the committed
source in isolation, synthetic tables or disposable CPU simulations with CUDA hidden.

## Comparability and timing

[ClippedSim](../../src/liteworld/campaign/physics.py) applies the same pre-gain limits to
warmup, no-op and every alternative on both actors. Delivered torque is
`g × clip(PD, −L, L)`. A 60% loss reduces both small-signal gain and maximum torque to 40%.
The caps are an added simulation assumption. Compare against capped no-op on the same key.
The uncapped calibration, earlier 85-tick pilot and native Stress scores cannot supply that
baseline. The proportional corrections use the current actor output and observed state. The
executed target enters the next observation even when the resulting torque saturates.

I tested both actors with [campaign setup](../../src/liteworld/campaign/screen.py) on disposable
keys `900000000 + 10000 × i` for force 185 N, loss 0.60, payload 14 kg, friction loss 0.995 and
sham in that order. All ten restored no-ops matched uninterrupted runs. All 30 extended pulses
matched setting the pulse length to 45 directly and running through 205, including integration
state, actor buffers, executed history, accumulated work, fall tick and terminal samples.
Across these 40 continuations delivered torque matched the formula at all 46,000 substeps.

Long actions run once over ticks 90–134. They leave 70 unassisted ticks, including 45 before
the full scoring window at 180–204. **Short success at 145 includes 15 assisted ticks** in
120–144 for long actions, zero for brief ones. The short chooser takes the first success in
bank order or no-op if all fail. Its full score confounds window, assistance and ties.
Report paired 15-vs-45 saves **and losses** for each shared maneuver. A larger bank can only
increase oracle coverage. The flat action charge also ignores duration.

## Conditions for accepting the screen

- [Authority code](../../src/liteworld/campaign/authority.py) lines 78–89 and 164–221 trust
  existing shards and silently omit unavailable actions. In synthetic tests, duplicate keys
  or removing `stance:45` from every eligible row still qualified all banks. This demonstrates
  a validation gap, without evidence of actual corruption. Verify 64 paired sham keys plus
  4 × 64 paired perturbed keys, one row per actor and key, exact levels by parity, common
  draws, finite fields, fall masks and ordered branches (18 when eligible on perturbed trials,
  only no-op otherwise). Bind shard hashes and the collector, setup, parent simulator and
  asset versions to the [lock](../../configs/cda_authority.json). The marker hashes only the
  design and physics module plus a distribution label. Reject mixed revisions or incomplete
  panels. An empty qualified list exits normally.
- Each actor needs ≥58/64 nominal successes, ≥2 families with 13–51/64 successes and ≤6 early
  failures each, and ≥13/256 unconditional saves with positive lower bound for the same bank.
  Synthetic 12-save and 13-save panels failed and passed respectively. With no-op available,
  the probability of missing all 13 saves in a family-stratified resample is at most
  `exp(−13)`. The lower-bound check adds little. The code uses seed 9417 in design order,
  differing from the [proposed protocol](protocol.md) seed 9401 in sorted order. Preserve
  the locked calculation and disclose the difference.
- The alternating 32/32 severity mixtures can pass with perfect success at one level and
  complete failure at the other. Show each level and unique incremental saves over the
  preceding bank. Family resampling lets severity counts vary. Add a fixed-count sensitivity
  analysis by level. Qualification measures opportunity versus no-op, with no evidence by
  itself for incremental authority, learnability, risk superiority or a causal controller
  effect. The collector never crosses return controllers.

**If the gate fails**, close this path before fitting or final access. One bounded diagnostic
would test timing on 32 fresh, predeclared force keys at 185 N, both actors, the unchanged
fixed bank, probes 82 versus 90 in separate branches and endpoint 205. Pair unconditional
saves, early failures and overlap by key. This tests earlier authority after all possible
onsets. It cannot reverse the original decision.
