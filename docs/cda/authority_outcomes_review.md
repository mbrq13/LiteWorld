# Independent review of capped authority and timing

**At `ea9901a`, all three nested banks pass the physical opportunity gate.** The
[locked rule](DECISIONS.md) advances the first, the 12-choice fixed bank including no-op.
Release the paired simulator and hindsight results. Keep claims about learned selection,
competitive advantage, nominal protection and transfer open. I used no pilot outcomes.

## Gate reconstruction

I checked the [archive](../../results/cda/authority_replay.zip) digest, all 80 shard hashes
and the committed design and physics hashes. All 640 controller-key rows and 9,344 branches
matched the schedule, level alternation, key-derived onset and command, action order,
finite history and score checks, horizon and fall masks. Both actors passed 64/64 sham
trials. No authority trial failed before tick 90. Frozen successes out of 64 in force,
actuator, payload and friction were 38, 31, 15, 64 on CTS and 45, 36, 49, 61 on MoE.
The first three families qualify on each actor. The actuator mixture hides a sharp
transition from 31 to 0 CTS successes and 32 to 4 MoE successes in two groups of 32.

I subtracted no-op success from maximum full success per key and resampled 64 keys within
each family 10,000 times in design order with seed 9417. All six [gate estimates](../../results/cda/authority_gates.json)
matched. Cells give saves out of 256 and the 2.5th percentile of gain in percentage points.

| Actor | Fixed | Add short proportional | Also add 45-tick options |
|---|---:|---:|---:|
| CTS100 | 63 / +19.92 | 68 / +21.48 | 79 / +25.78 |
| MoE-CTS137 | 52 / +15.62 | 58 / +17.97 | 63 / +19.53 |

**Long options alone** added 11 CTS successes (+4.30 points, descriptive paired 95%
interval 1.95–7.03) and five MoE successes (+1.95, 0.39–3.91) beyond all 15 brief
choices. Four CTS and all five MoE gains came at 60% motor loss, seven CTS gains at
18 kg payload. The draft's 16 and 11 versus fixed include the short proportional additions.
Replacing brief actions individually can hurt. Across 256 keys the long versions gained/lost
14/37, 21/17 and 19/21 successes on CTS for extend, boost and stance respectively, versus
13/49, 44/13 and 31/14 on MoE. The reported MoE boost 17/0 under 60% loss and extend
0/20 under force are correct. The boost rescued all five additional MoE cases, with overlap.

## Timing and release edits

I paired the 128 [timing rows](../../results/cda/timing_trials.csv) by actor and key. Frozen
success matched at both probes (CTS 19/32, MoE 21/32). Tick 82 versus 90 rescued 12 versus
9 on CTS and 9 versus 5 on MoE. Every later save was also an earlier save. One MoE key
failed before 90 and remained unsuccessful at 82. The reported paired bootstrap changes
of +9.38 [0, 21.88] and +12.50 [3.12, 25.00] points reproduce with seed 9401. Only three
and four keys differed. Exact two-sided paired sign tests give 0.25 and 0.125 respectively.
Describe this as earlier **oracle** opportunity under a 185 N push. The available history,
force remaining and time to endpoint all change. The CSV permits checking the paired totals,
without independently reconstructing the timing branch maxima.

- In [the draft](../../paper/cda_v0.tex) lines 27 and 52, scope timing to hindsight and caps
  to the new capped experiments. Historical replay and the calibration sweep were uncapped.
  Line 73's “18 paired keys” counts controller trials. The [sweep](alternative.md) had
  12 distinct keys, six shared by both actors and six MoE only.
- Line 57 should say absolute **success** regression. The [pilot](../../src/liteworld/campaign/pilot.py)
  also fits paired utility. Requested coverage ceilings need achieved action rates. The
  randomized frequency control uses the sham label at evaluation and can enter comparator
  selection. Label it a stratified diagnostic if selected and withhold deployability claims.
- The [report generator](../../scripts/cda_report.py) lines 110–120 indexes a potentially
  null candidate and includes only the pooled frozen contrast in the abstract. Handle no
  eligible candidate explicitly. Report the gate verdict, both actors, seed variation, sham
  checks and selected comparator before interpreting validation. A pilot cannot establish
  the final nominal guarantee.
