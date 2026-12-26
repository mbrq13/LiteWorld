# Matched Go2 simulation

[Sim](../../src/liteworld/cc/sim.py) implements the local CPU task in the
[prospective protocol](PROTOCOL.md). Run from the repository root with the
project environment, `PYTHONPATH=$PWD/src` and `OMP_NUM_THREADS=1`,
`OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`. Use one reusable instance per
controller in each process. Load the pinned assets with
[`scripts/fetch_gauge.sh`](../../scripts/fetch_gauge.sh) if needed.

## Assets and timing

The [RoboGauge pin](../../configs/cf.json) is
`add2c7ee0185ea8fd93d242f86e1c8cac6e9913b`. At load time the simulator checks
the [SHA-256 manifest](../../results/cf/gauge_assets.sha256) for these four
files under `.cache/cf/RoboGauge/resources`.

| Use | Relative path |
| --- | --- |
| Robot | `robots/go2/go2.xml` |
| Level plane | `terrains/flat.xml` |
| `cts` | `models/go2/go2_cts_max2_100k.pt` |
| `moe` | `models/go2/go2_moe_cts_137k_0.6739.pt` |

Local runs use MuJoCo 3.3.7, NumPy 1.26.4 and PyTorch 2.5.1 on CPU.
Keep RoboGauge's separate `.cache/cf/deps` out of this Python path. The
official pipeline uses a different MuJoCo version, randomized observation
noise and delay, goal logic, resets and scores. This local experiment uses
clean sensors, zero delay, the Go2 XML's contact settings, and the fixed
clock and endpoints below. The two XML visual `global` entries are merged
and the flat plane is mounted on a kinematic body to allow a vertical drop.
The meshes, inertias, actuators, collision geometries and sensors remain
available through `sim.model` and `sim.data` for rendering.

Reset places the base at (0, 0, 0.445) m, upright, at rest, with the
configured default joints and zero policy memory. There are no extra
settling steps. Tick `t` starts at `0.02 t` seconds. Inference runs once
per tick, then the held position target drives **ten** PD torque updates
and MuJoCo steps of 0.002 s each. `run(end)` advances up to the boundary
before tick `end`. A failure in any of the ten steps of tick `t` is labeled
`t`. Thus `0 <= fall < 85` means failure before the first probe.

## Matched draws and physical levels

Use the same integer `seed` for both controllers, all severities and all
branches of a scenario. The caller assigns disjoint split keys. Reset
uses `numpy.random.default_rng(seed)` (PCG64) in this order.

1. Draw the original forward command in m/s uniformly on [0.45, 0.85)
   for ID or [0.90, 1.00) for OOD. The lateral and yaw targets are zero.
   OOD changes only the command range.
2. Draw the shift phase with `integers(75, 80)`, uniformly selecting
   tick 75, 76, 77, 78 or 79. Execute nominal control from tick zero.
3. Draw a world-horizontal bearing uniformly on [0, 2π) radians from
   +x toward +y. Only the impulse and force use it.

There are no later random draws. Physical changes start before integrating
the selected tick. `reset("sham", 0, seed)` draws the same scenario and
reports the scheduled pseudo-onset, leaving the dynamics unchanged.
`level` is a physical magnitude. The initial grids below are in increasing
severity order. Each trial changes one quantity.

| Kind | Five levels | Implementation |
| --- | --- | --- |
| `impulse` | 8, 14, 20, 26, 32 N·s | Constant horizontal force of level / 0.02 N at the base center of mass for one tick |
| `force` | 25, 45, 65, 85, 110 N | Same application point and bearing for 30 ticks (0.60 s) |
| `friction` | 0.50, 0.75, 0.90, 0.95, 0.99 fractional loss | Scale sliding friction of the floor and all four priority-one feet by 1 − level. The effective foot coefficient changes from 0.4 to 0.20, 0.10, 0.04, 0.02 or 0.004 |
| `payload` | 3, 6, 9, 12, 15 kg | Add a point mass at the base center of mass, keeping pose, velocity and central rotational inertia fixed. Recompute MuJoCo constants on scratch data |
| `actuator` | 0.20, 0.35, 0.50, 0.65, 0.80 fractional loss | Multiply all twelve motor gains by 1 − level, reducing actual joint torque for the same PD input |
| `support` | 0.04, 0.10, 0.18, 0.28, 0.40 m | Lower the horizontal plane instantaneously while keeping the robot state continuous. Support is absent during flight and returns naturally on landing |

The force is cleared at the end of its final tick. Friction, payload,
motor changes and the lower landing elevation persist until reset. The
drop models a disappearing support surface above a lower floor. Gravity,
gait and the intervention determine time aloft. Base height is vertical
clearance above the active plane, including after the drop.

## Frozen inference and interventions

Both policies use RoboGauge's identity joint permutation. Each leg has
hip, thigh and calf channels, in FL, FR, RL, RR order. Default angles
in radians are (0.1, 0.8, −1.5), (−0.1, 0.8, −1.5), (0.1, 1.0, −1.5),
(−0.1, 1.0, −1.5). The observation is a float32 vector with zero-based
half-open slices.

| Slice | Policy input |
| --- | --- |
| 0–3 | Body angular velocity × 0.25 |
| 3–6 | Unit downward world direction in the body frame |
| 6–9 | Forward, lateral and yaw commands scaled by (2, 2, 0.25) |
| 9–21 | Joint angles minus float32 defaults |
| 21–33 | Joint velocities × 0.05 |
| 33–45 | Previous executed normalized action, initially zero |

The CPU TorchScript modules run in evaluation and inference modes. MoE
returns auxiliary values alongside its action. Only the action drives
the motors. For a residual `r` in radians, the executed action is
`a = network_output + 4 r` and the joint target is `default + 0.25 a`.
The next input records this **executed** action. Each substep sets
`ctrl = 20 (target − q) − 0.5 qdot`. The pinned motors compile without
active control limits. No additional torque clip is imposed.

The fixed bank acts for 15 ticks. A nonzero index in `run(end, action)`
starts immediately. Short calls carry the unfinished maneuver into
subsequent `run(end)` calls, including frame-by-frame rendering. A second
nonzero choice requires the previous one to have finished. At expiry the
original command, zero residual and original controller resume.

| Index | Group | Action and rule |
| --- | --- | --- |
| 0 | noop | `noop` starts no maneuver and incurs no charge |
| 1–4 | command | `stop` sets forward to 0, `accelerate` sets it to 1 m/s, `left` and `right` retain forward and set lateral to +0.65 or −0.65 m/s |
| 5–8 | joint | `extend` adds (0, −0.10, 0.20) rad per leg, `crouch` negates it, `hips_left` and `hips_right` add +0.15 or −0.15 rad to all hips |
| 9–11 | feedback | `catch`, `level`, `brace` recompute the corrections below every tick |
| 12 | switch | `switch` temporarily selects the other frozen policy |

Let `x = gravity_x + 0.10 ω_y`, `y = gravity_y − 0.10 ω_x`, using
unscaled body rates in rad/s from the current observation. `catch` sends
`(speed + 2.5 x, 2.5 y, −0.5 ω_z)`, clipped componentwise to (±1 m/s,
±1 m/s, ±2 rad/s). For `level` the four calf corrections are
`0.65 (x+y, x−y, −x+y, −x−y)`. For `brace` add 0.12 rad to each before
clipping. Both clip each calf correction to ±0.20 rad and apply its
negative half to the corresponding thigh. Feedback uses only policy
inputs. The original speed remains the scoring target for every action.

Both exports have identity normalization and replace a mutable
`history` tensor of shape [1, 5, 45] in each forward call. This attribute
is absent from `state_dict()`. At both switch boundaries the incoming
module receives a clone of the outgoing module's memory. This is equivalent
to observing the executed trajectory with both modules. Only the acting
one needs inference at each tick.

## Probes, checkpoints and scores

`history()` returns a new [10, 45] float32 array, oldest first. At decision
`t` the first nine rows contain the actual inputs at ticks `t−9` through
`t−1`, zero padded before reset. The last row is the current input before
the new choice. Reading it does not advance the policy. A checkpoint stores
MuJoCo integration state including time, warm start, controls, applied
forces and platform pose, all model arrays varied here, both policy
memories, executed action, input history, scenario draw, maneuver clock
and accumulated scores. Restore uses independent copies. Branches must use
the same base controller.

```python
from liteworld.cc.sim import ACTIONS, Sim

sim = Sim("cts")
sim.reset("sham", 0, seed=7)
sim.run(85)
features = sim.history()
anchor = sim.snapshot()
sim.run(185)
baseline = sim.metrics()
sim.restore(anchor)
sim.run(135, ACTIONS.index("catch"))
short = sim.metrics()
sim.run(185)
full = sim.metrics()
```

For two probes, run the first choice from 85 to 105, read the resulting
history and run the second choice from 105 to 185. A single intervention
at 85 covers ticks 85–99. Only nominal control runs on the remainder of
a single-probe branch. The short endpoint scores ticks 110–134, the full
endpoint ticks 160–184.

- `fall` records the first tick with any post-step base clearance below
  0.16 m or body-up cosine below 0.5, or −1. `survival` is one only if
  no such failure occurred. Every rollout continues through its endpoint.
  Under the [post-failure amendment](AMENDMENTS.md), validation and later
  trials zero torque from the next substep after failure. Earlier
  calibration trials retain active control. The internal policy history
  still updates while motor output is disconnected.
- At each tick end rotate the free base's world linear velocity into the
  body frame. The planar error is the Euclidean distance between its first
  two components and (original speed, 0). `error` reports its **raw**
  mean over the most recent 25 ticks, or all available ticks if shorter.
- `success` requires survival, a full 25-tick window, mean planar error
  ≤ 0.35 m/s, mean absolute body yaw rate ≤ 0.6 rad/s at tick ends, and
  upright cosine ≥ 0.85 at every physics step in that window.
- `return` is `success + 0.25 survival − 0.1 mean_cost − 0.02 count`.
  Take the same window, cap each planar error at 2 m/s, and assign 2
  from the first failure tick onward for the absorbing score. Average
  those costs. Count each initiated nonzero intervention once.
- `energy` is cumulative absolute mechanical work in joules, summing
  `abs(actual joint torque × joint displacement)` across motors and
  substeps. Semi-implicit Euler uses the updated hinge velocity times
  0.002 s for displacement. Passive substeps contribute zero motor work.
  `tilt` is maximum body inclination in radians across all substeps,
  including motion after failure.
- `onset` is the sampled shift tick. `steps` counts all physics steps
  since trial reset, including the prefix shared by restored branches.
  A full rollout has 1,850 steps and a continuation from 85 to 185 adds
  1,000 new steps.

Run `python -m pytest -q tests/test_cc_sim.py` for the CPU checks. These
use diagnostic key 7 for direct export and torque replay, perturbation
effects, checkpoint order, the two switch directions and score accounting.
They do not estimate nominal reliability or select a severity.
