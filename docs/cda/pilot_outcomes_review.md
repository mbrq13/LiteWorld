# Independent review of the completed learning pilots

**The four-family validation gate failed. Keep splits 109–111 reserved.** The
[decision log](DECISIONS.md) and [pilot implementation](../../src/liteworld/campaign/pilot.py)
require a joint pass before the [final lock](../../src/liteworld/campaign/final.py).
The evidence supports a negative validation report. It leaves the final effect unknown.

## Independent checks

I reviewed coordinator outputs against the code at `097fe02`. I verified all 168
pilot shard hashes, the sorted family schedule, disjoint keys in splits 104–107,
ordered actions, early failures and the 21 checkpoint hashes and training-input
digests. Two failed training rows were excluded from scaling and fitting. Reading
the saved weights on CPU, I reproduced 63 thresholds and all 44,352 learned
selection and validation choices. All 57,024 logged decisions including controls
matched the selected branch scores. I did no tuning, simulation, refitting or
final-split access. The audited files contain no reserved keys. This review cannot
certify activity outside those files.

I reranked the 27 arms using selection results alone, screening sham harm and error
before ordering by success, charged utility and lower intervention frequency. The
paired behavior settings 0.3 and 0.6 had identical thresholds across all fits.
The first, `paired-behavior-0.3`, advanced against `risk-behavior-0.6`.
These numbers are requested calibration ceilings. On validation the rules acted
77 and 120 times respectively in 768 repeated trials, including six forced
abstentions. This comparison does not isolate the loss function at equal coverage.

## Four-family validation at tick 90

I averaged matched differences over fits 11, 29 and 47 and applicable actors
inside each key, then resampled whole keys within family 10,000 times with seed
9401 and equal family weights. The 95% percentile intervals condition on these
fits. The 128 perturbed keys are the independent units. Frozen, paired and risk
achieved 504, 510 and 520 successes in 768 repeated trials.

| Contrast | Recovery change in percentage points [95% interval] | Wins / losses |
|---|---:|---:|
| Paired minus frozen | +0.78 [−0.65, +2.34] | 14 / 8 |
| CTS100 only | +0.26 [−2.08, +2.86] | 8 / 7 |
| MoE-CTS137 only | +1.30 [0.00, +2.60] | 6 / 1 |
| Risk minus frozen | +2.08 [+0.13, +4.17] | 29 / 13 |
| Paired minus risk | −1.30 [−3.52, +0.78] | 23 / 33 |

The paired gain fell below five points. The pooled and both actor lower bounds
failed strict positivity, as did the comparison with risk. The pooled fit gains
of +1.17, 0.00 and +1.17 passed the nonnegative seed rule. One sham intervention
in 384 trials caused no lost successes. The upper bound on added mean error was
0.0000393 m/s, passing the pilot screen. Zero harmed keys among 64 still permits
4.57% harm at the one-sided 95% bound, above the final 2% limit. The risk point
estimate was higher, but the direct interval includes zero. Paired minus risk
utility was −0.01987 with the charge and −0.02099 without it.

## Early-force validation at tick 82

I linked all 160 residual validation histories to the discrete pilot by float32
history digest, actor and key, and matched their frozen scores. The 1,152 training
actions contained 56, 49 and 53 discordant exploration pairs across the fits.
I reproduced all three cutoffs and 480 residual decisions from saved policies.
On 48 force keys, residual and frozen each achieved 144/288 successes. There were
two saves and two losses, for 0.00 points [−1.39, +1.39]. Fit changes were −1.04,
+1.04 and 0.00. Residual acted 24/288 times on force and once in 192 sham trials.
Zero harmed sham keys out of 32 gives an 8.94% upper bound.

On those same force keys, paired and risk each scored 143/288 with 42 and 22
actions respectively. Paired minus risk was 0.00 points [−4.17, +3.47].
Residual minus risk was +0.35 [−2.78, +3.82]. The continuous residual changes
the action space, supervision and model capacity. These scoped comparisons
cannot establish equivalence, isolate the benefit of policy gradients or
substitute for the four-family gate.

## Release scope

Report the failed gate and signed paired-minus-risk interval together in the
abstract and results. Keep archived development gains and hindsight authority
separate from validation. Preserve the selected arms and observed coverage even
if another validation arm looks better. The earlier concern about sham-aware
random allocation was addressed in `f8962b9`. Update the synthetic-only status in
[the residual note](residual_rl.md) when releasing completed results. Retain
decision rows and provenance for independent checks. Neither pilot establishes
general controller transfer, hardware safety or a confirmed gain.
