# Frozen fit audit, 26 December 2026

**Pass for artifact consistency and decision replay.** The CPU verifier
matched all 42 checkpoints, 60 pilot metrics, 3,840 recorded first choices,
42 margin grid entries and 19,008 learned selector decisions. The winning
GRU had mean selection utility 1.013852. Two findings affect interpretation.
The conservative aggregate policy often disagreed with its data collection
policy, and large previous-action values after failure dominated some input
scales. The freeze was preserved.

## Scope and provenance

I used source revision `99b7199`, the [fit schedule](FITS.md), the
[post-failure amendment](AMENDMENTS.md) and the [review response](RESPONSE.md).
The study registry recorded the freeze at 16:40:55 UTC. The PI ran the
initial verifier before opening held-out data. My first CPU replay after
the shared lock was released matched the contents of
`results/cc/prefreeze_check.log` line for line. The committed verifier adds
the deployment digest check and diagnostics for input scales and disagreement.
Its final single-threaded pass took 8.19 s wall time against frozen files.
I read only fit-stage artifacts, gate records and the registry through
the freeze. I ran no fitting, GPU work, simulation or held-out analysis.

| Item | SHA-256 |
| --- | --- |
| Initial verifier used by the PI | `e850dca74d88bd6f162c16e11fec72261dc187b7c2faabfcd09217158f570e79` |
| PI's prefreeze log | `3202baf668396169ccabf393231af234ecad762eefed57bed33d1da68e28a347` |
| Authorization | `6527eff3c830820c43f93f38a59ae8c759405da9da78aedd0329fe96f60cb02d` |
| Deployment | `5bab7097729a5af7de50c4dac7dc87ffe794c9e34d7351573158501571bfc310` |
| Selector source | `1edc9141b5cfebc36119f3985e624765b27e1d22a3c2708302a67b7a5637519b` |
| Learner source | `70579b74fd6d402442405c0e270347ce5db18d0a6d9c8529265891749a02ecf2` |
| Proposal actions and hashes | `a465ab3d4557d392077bae1d20b566bc9b99288ed0de9c9cccf8cd5c87bb1569` |

To reproduce against the original frozen study, run this from the repository
root with the pinned environment. Set `LW_CC_ROOT` to the study root. The
[verifier](../../scripts/cc_verify_fit.py) reads the five named tables and
stops reading the registry at the first freeze.

```bash
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
CUDA_VISIBLE_DEVICES="" "$LW_CC_ROOT/.venv/bin/python" -B scripts/cc_verify_fit.py
```

## Schedule and replay

The gate authorized global action IDs 0–11, starting with no-op and excluding
switch. I reconstructed task order, local columns, simulator and collector
hashes, shard sizes, controller assignments, scenario commands and onset draws.
The roll-in table omits key IDs. I checked its task digest, controller order
and key-derived command against every prefix. All stored arrays were finite.
Early flags agreed with branch fall times, and falls before the last 25 ticks
incurred the absorbing penalty plus all intervention costs.

| Stage | Shards | Rows | Already failed | Executed physics steps | Registry seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| First training probe | 120 | 960 | 0 | 12,336,000 | 1,562.11 |
| Architecture selection | 48 | 384 | 0 | 4,934,400 | 593.74 |
| Acquisition prefix | 60 | 960 | 0 | 816,000 | 87.64 |
| Unique second probes | 342 | 2,736 | 59 | 29,138,400 | 3,075.04 |
| Margin calibration | 72 | 576 | 7 | 6,768,000 | 766.37 |

The five stages used 53,992,800 physics steps with shared work counted once.
The two training halves, selection and margin contained 480, 480, 192 and
576 distinct keys respectively, with no overlap across those four sets.
Each margin key appeared exactly once. Replicate parity fixed controller,
and replicate modulo four fixed the nominal probe, giving 144 rows in each
controller by probe cell. This verifies the key assignment. It cannot prove
statistical independence of observations.

## Selection and acquisition

I reloaded the 12 pilots and computed argmax choices on the 384 selection
rows. Rate, sustained success, utility, gain and regret matched the parsed
CSV values exactly for every fit. Disagreement counts rows where the three
seed choices differed from unanimity.

| Kind | Seed 11 | Seed 29 | Seed 47 | Mean utility | Disagreement |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | 1.010615 | 0.987159 | 0.990177 | 0.995984 | 334 |
| Quantile | 1.002415 | 1.015832 | 1.006163 | 1.008137 | 124 |
| Rank | 1.018638 | 0.983896 | 0.991917 | 0.998150 | 337 |
| GRU | 1.011923 | 1.018589 | 1.011044 | **1.013852** | 294 |

The architecture and deployment records agreed with this winner. The
three proposal hashes matched the winning checkpoints. All 960 static and
2,880 GRU choices matched the roll-in record. The three GRU seeds disagreed
on 746 of 960 prefixes. Deduplicating by prefix and action reproduced the
ordered second table, including recorded roll IDs and the remaining four
command-override frames at the start of the tick-105 histories.

Each comparison arm used 960 common first and 960 aligned second rows,
with identical keys, controllers, levels and charged steps. The recorded
23,376,000 steps per arm include the 816,000 prefix steps. Adding shared
selection and margin data gives 35,078,400 per arm before deduplication.
The 12 pilots used 240 updates each. The 30 refits used 480 each, including
separate utility and risk fits per arm and seed. This gives 17,280 recorded
updates and 50.74 s of logged fit time. Metadata and code establish the
scheduled budgets. Inference checkpoints omit optimizer traces.

| Seed | Changed roll-ins | Failed static / aggregate | Aggregate raw vs pilot | Aggregate conservative vs pilot | Conservative active / same active action as pilot |
| --- | ---: | ---: | ---: | ---: | ---: |
| 11 | 779 | 15 / 21 | 698 | 741 | 61 / 39 |
| 29 | 870 | 15 / 24 | 702 | 826 | 97 / 44 |
| 47 | 847 | 15 / 18 | 722 | 808 | 72 / 39 |

The two comparison columns count action disagreements on the same 960
acquisition prefixes per seed. These are training diagnostics. Aggregation
sampled histories induced by an unthresholded pilot. The final selector
abstained on most of those prefixes.

## Checkpoints and input scales

For every checkpoint I matched the exact weight hash against deployment,
the sidecar and registry against the ordered training bytes for observations,
ID, utility and success, and the stored mask against the design. Each of
the six source fits used 960 static rows exclusively from its source and
had a zero ID mask. With histories fixed, flipping IDs left source-only
and ID-disabled control outputs unchanged. ID-enabled control predictions
changed. Across all 42 models the largest error in a saved mean or standard
deviation relative to float64 replay was 0.00209 in raw units. Every error
was below 0.0000025 of its feature's training standard deviation.

**Post-failure inputs affect normalization.** Ten of 2,736 unique second
histories exceeded 100 in absolute value, three on nominal roll-ins. All
ten were already failed MoE impulse histories from six keys. Only previous
action channels 33–44 exceeded that diagnostic threshold. The largest
absolute input was about 2.97 million. The amendment disconnected motors
after failure while the controller continued processing observations.
The locked fit retained failed rows and computed moments before clipping.
Across those 12 channels, the static standard deviations ranged from 181
to 3,870, compared with 0.71 to 1.86 on reachable static histories alone.
For aggregate seed 29 the corresponding ranges were 1,029 to 21,663 and
0.79 to 1.91. This compresses ordinary previous-action variation and may
affect comparisons. The effect on recovery cannot be inferred from this audit.

## Independent reconstruction of calibration

From CPU predictions, I recomputed the risk filter, first feasible
maximum, strict thresholds, selected gains including zeros for abstention,
sample standard errors and a penalty of 2.5 standard errors. Counts
and winning margins matched exactly. All 42 grid means, standard errors
and adjusted means matched within 1e−12 absolute tolerance. The table
shows intervention counts out of 576 and realized gains at the chosen margin.

| Arm | Seed | Raw | Feasible positive | Selected | Margin | Mean | SE | Adjusted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Static | 11 | 389 | 198 | 53 | 0.4 | 0.060571 | 0.011117 | 0.032779 |
| Static | 29 | 501 | 274 | 55 | 0.4 | 0.073420 | 0.011846 | 0.043805 |
| Static | 47 | 505 | 307 | 84 | 0.2 | 0.067453 | 0.012529 | 0.036131 |
| Aggregate | 11 | 435 | 191 | 35 | 0.4 | 0.030053 | 0.008910 | 0.007778 |
| Aggregate | 29 | 499 | 331 | 39 | 0.4 | 0.032830 | 0.008279 | 0.012133 |
| Aggregate | 47 | 495 | 279 | 38 | 0.4 | 0.038505 | 0.008831 | 0.016426 |

Independent choice logic and the frozen selector agreed on all 33 learned
rules across all 576 rows. Every rule abstained on the seven failed rows.
Static and aggregate raw choices differed on 363, 427 and 433 rows by seed.
After calibration they differed on 53, 59 and 76. These are in-sample margin
diagnostics with nominal histories. They provide no generalization or safety
guarantee. The audit shares the checkpoint inference implementation and
uses recorded branch outcomes. It does not independently reproduce training
dynamics, simulation or any held-out result.
