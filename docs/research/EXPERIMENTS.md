# Experimental results

All figures below come from the new campaign. The [historical audit](HISTORY.md)
separates V1–V5, CC and CDA, and leaves the unattested GPU duration figures
apart. There are 136 independent calibration keys and 336 diagnostic keys,
with two actor trajectories per key and four matched continuations. The
diagnostic partitions are 144 acquisition, 96 validation, 48 nominal and 48
speed-plus-push OOD. The predeclared final keys and historical 109–111 stay closed.

## Physical screen

| Calibration | Keys | Frozen | Best fixed duration | Active hindsight | Live disagreement |
|---|---:|---:|---:|---:|---:|
| Broad loss and restoration | 24 | 93.75% | 97.92% | 97.92% | 0.00% |
| Coupled power loss and late restoration | 48 | 68.75% | 80.21% | 83.33% | 10.94% |
| Boost followed by stance-weighted support | 64 | 70.31% | 81.25% | 82.81% | 8.59% |

The threshold required 10% disagreement and five points above the best fixed
active policy. The selected bounded development diagnostic retained the second
setting and fixed 900 ms reference. Its independent validation keys yielded
55.73% frozen recovery, 76.04% fixed recovery and 78.65% active-oracle recovery.
Only 5 of 48 calibration schedules had any restoration before the second
stopping point. This was primarily a test of intervention persistence under
power loss.

## Acquisition and learning

At the 550,000 tail-step cap, sensitivity found 32.67 discordant live pairs
per fit versus 27.33 under uniform sampling, with 860,333 versus 858,087 total
substeps including prefixes. The acquisition policy used a 25% random
mixture and trained on purchased histories only. A live serialized reset
audit checked 16 scenario purchases per strategy with exact cached outcomes.
It saw 14 versus five discordances at 141,280 versus 142,880 tail steps.

| Validation contrast | Recovery change, pp [95% paired interval] |
|---|---:|
| Sensitivity minus uniform, cap | −0.13 [−1.69, 1.30] |
| Sensitivity minus uniform, 24 purchases | −1.30 [−2.99, 0.26] |
| Sensitivity minus uniform, 48 purchases | −0.78 [−2.60, 1.04] |
| Sensitivity minus uniform, 96 purchases | −1.04 [−2.60, 0.26] |
| Uniform minus fixed 900 ms, 96 purchases | +1.04 [−0.65, 3.13] |
| Candidate release-risk minus fixed 900 ms, 96 purchases | −2.47 [−5.47, 0.26] |
| Analytical tilt/rate minus fixed 900 ms | −6.25 [−9.77, −3.12] |

The statistics weight global and paired-leg strata equally. Raw rates weight
each scenario equally. On nominal keys with the main sensitivity model, no
success was lost, but 48 independent keys only give a 6.05% one-sided
upper bound. The scheduled initial boost disqualifies an autonomous
nominal-start protection claim. Under the combined OOD shift, the
96-query sensitivity model was −1.56 points versus the fixed duration
[−5.73, 3.12]. These are pilot intervals without multiplicity correction.

Three GPU fits per arm compared deconfounded input histories, MLP, GRU, TCN,
and direct, marginal and joint heads at the same uniform acquisition budget.
Their point estimates against the fixed duration ranged from −2.21 to −0.26
points. The outcome supports neither a more complex architecture nor
longer optimization. The acquired useful-label count is not a surrogate
for deployed utility. Further model selection would require a new design.

See [per-episode results](../../results/crs/episodes.csv), [query and cost
tables](../../results/crs/acquisition.csv), [learning curves](../../results/crs/neural_curves.csv),
and [bootstrap summaries](../../results/crs/effects.json).
