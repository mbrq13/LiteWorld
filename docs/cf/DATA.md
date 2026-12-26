# Reproducing the branch experiment

## Files and splits

Every source episode has one compressed NumPy archive in `datasets/cf/{train,val,test}/<seed>.npz`. Use `np.load(path, allow_pickle=False)`. [Manifest](../../results/cf/manifest.csv) lists file hashes and tick counts. Train, validation and test have 625, 64 and 80 independent scene draws. The geometry and parameter generators are shared across predictive splits, with distinct sampled configurations. The new control benchmark uses a separate generator with explicit shifts. [Protocol](PROTOCOL.md) lists seed blocks. [Data code](../../src/liteworld/cf/data.py) is the authoritative sampler.

| Array | Shape or type | Meaning |
|---|---|---|
| task | JSON string | Source seed, external speed, geometry, mass increment, friction, inertia factor, motor factor, push and switch times |
| h | (T+1,48) | Physical state, 12 joint angles, 12 joint rates, 12 previous actions, previous command |
| d | (T,80,80) uint8 | Optical depth at decision time in units of 4/255 m |
| events | (T,3) | Prefix instability, fall and barrier contact indicators |
| t | (8,) | Zero-based decision indices. Multiply by 0.1 for seconds after settling |
| integration | (8,D) | MuJoCo mjSTATE_INTEGRATION vectors, including actuator inputs, time, forces and solver warm start |
| memory, last | per anchor | Serialized TorchScript history and previous CTS output |
| u | (8,6,3) | Six commands in body coordinates, each held for up to six ticks |
| y | (8,6,6,15) | Nine state channels, three event flags, world displacement x and y from the anchor, then validity |

The nine state channels are average forward and lateral velocity, yaw rate, two projected gravity components, roll and pitch rates, vertical clearance and heave. Contact is checked every 2 ms. Other events are measured every 100 ms. A terminal fall is a valid target. Subsequent rows are zero padding. Physical losses use the validity channel. The horizon label represents any occurrence through the end of physical exposure. A fall precludes subsequent contacts. The hazard loss removes later ticks for each individual event after its first occurrence in a window.

The shared source is an exploratory roll-in of at most 54 decisions. A random command is held for nine ticks. Four reference ticks are drawn without replacement, then four more from the remainder. The latter receive weight 1.05 when a scheduled change, perturbation or logged adverse event lies within the next six ticks and 0.05 otherwise. These hindsight labels affect sampling only. The episode record contains every realized exogenous quantity, so branches do not draw new random forces. The prefix exploration generator uses seed + 10000. This arithmetic offset can coincide with a different split's task seed. The random streams should use independent seed namespaces in future studies. The splits share no realized physics tuples or source episode IDs. Prefix states at reset may coincide across episodes.

All six actions are legal displacements from the reference. They include nominal, −0.36 and +0.32 m/s longitudinal adjustments, two ±0.59 m/s detours with −0.10 m/s longitudinal adjustment and a sampled yaw or combined braking turn. The source records contain no replicated camera frames across branches. The first five choices are fixed and only the sixth varies across anchors. Within-episode branches and windows are dependent.

## Replay a branch

Run from the repository root with assets installed and generated or unpacked branch data.

```python
import json
import numpy as np
from liteworld.cf.data import ROOT, rollout
from liteworld.v2.course import Course, CourseSim

with np.load(ROOT / "test/730000.npz", allow_pickle=False) as f:
    sim = CourseSim()
    sim.begin(Course(**json.loads(str(f["task"]))))
    i, j = 2, 4
    saved = [f[k][i] for k in ("integration", "memory", "last")]
    observed = rollout(sim, int(f["t"][i]), saved, f["u"][i,j], None)
    np.testing.assert_array_equal(observed, f["y"][i,j])
```

Restoration sets the current model parameters first, then replaces the integration state. At the switch tick the new parameters are applied by the transition itself. The policy has no sampled action noise. The gait's unregistered history and last action are restored separately. Every episode replays its first nominal branch after the alternatives. Tests additionally compare an uninterrupted prefix to a restored rollout crossing a switch.

The [branch table](../../results/cf/test_branches.csv) includes the time to first failure, progress and recovery. Recovery requires two subsequent ticks without any event after the first unstable tick, timed to the end of the second stable tick relative to instability onset. Empty fields can mean no instability or no observed recovery. Negative short-window displacement is retained. Episode-level effective progress is clipped and zeroed on failure. These quantities have different denominators.

## Training reproducibility

The [conventional model](../../src/liteworld/cf/model.py) samples at most 20 eligible starts per V2 training episode with a fixed RNG (119), then samples 30,000 windows without replacement. The cost control takes the first 15,456 of that permutation. Predictors use frames at history indices 0, 4 and 9. The first observation is repeated at the left boundary. Depth is pooled to 10 × 10. A 780-dimensional feature vector is normalized per channel with training-only moments and clipped to six standard deviations. The blind ablation zeros the normalized visual block. No replay vector or simulation label is an input.

The physical head predicts nine state components and two displacement components. A direct decoder receives a causally masked prefix and mask bits. The alternative uses a GRU initialized from the same feature encoder and recurrently consumes future commands. The two-model hybrid averages probabilities after calibration and averages predicted motion. The rank loss uses the difference in cumulative event log odds across discordant alternatives. Loss averaging gives a gradient even when some events are rare, with zero ranking contribution on batches with no discordance. Event enrichment, paired comparisons and calibration address imbalance. No inverse-frequency BCE weighting was used.

AdamW in FP32 uses learning rate 0.002, decay 0.004, gradient norm cap 2 and at most 30 epochs with six stale epochs allowed. Batches contain up to 768 alternative windows. Selection uses deterministic validation prediction loss, omitting the ranking term. All methods share **branched validation** for stopping and Platt calibration. Thus the conventional training condition still benefits from limited branched validation. Calibration and checkpoint selection share cases, which makes validation scores optimistic. Test labels were excluded from both operations.

## Operational boundaries

No controller receives the future schedule. Constant reference speed is supplied for internal tests. Every method has the same outer bounds, nominal gait and 10 Hz decision interval. Candidate distributions, steering preferences and lookahead vary across planner families. Only within-planner comparisons isolate a change to the hazard estimator. See [the main protocol](PROTOCOL.md), [planner follow-up](FOLLOWUP.md) and [cost check](BUDGET.md).

RoboGauge uses the upstream goal-feedback law, including its own velocity limits. Robot trajectories can induce different future targets. Metric calls see the original per-step goal. The zero-shot adapter reads noisy body and joint sensors, approximates clearance by 0.30 m, estimates forward velocity from the instantaneous body-frame sensor, and supplies only a forward correction when the observed forward target exceeds 0.8 m/s. This threshold uses upstream floating-point commands. It recomputes every five gait cycles and clips forward speed to ±1 m/s. No online learning occurs.
