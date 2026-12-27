# Go2 control and continuation review

Development diagnostic on top of `8082ab1`. The [historical simulator](../../src/liteworld/cc/sim.py),
[release audit](../cc/CONTROLLERS.md) and historical results are unchanged.
This experiment uses a [subclass](../../src/liteworld/campaign/physics.py)
with explicit torque limits. It evaluates what a single brief correction can
achieve in simulation. No fitting, policy switching, held-out selection or
final evaluation is involved.

## Findings

**MoE had limited room for rescue at the historical severities.** It
recovered on 42/48 fresh perturbed draws, including every motor-loss and
payload draw. Five of the six misses were tracking failures after the
sustained push. All five stayed upright, with final mean planar errors
of 0.402–0.522 m/s against a 0.35 threshold. The remaining impulse case
fell at tick 93. The fixed bank could save three of the six in hindsight.
Adding the torque-shaped alternatives saved no additional MoE cases.
For CTS the corresponding figures were 30/48 nominal, 15 fixed saves
and one additional save. These counts exclude sham and the extra loss level.

Each row below covers eight paired draws. The first three counts are
nominal short success, full success and full survival. The next three
count **nominal failures with at least one full success** in the indicated
bank. Feedback is a subset of fixed. The last column counts shaped saves
unavailable from fixed. No case failed before the probe.

| Policy | Condition | Short | Full | Alive | Fixed | Feedback | Shaped | Shaped only |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CTS | 50% motor loss | 8 | 3 | 8 | 5 | 5 | 5 | 0 |
| CTS | 60% motor loss | 1 | 0 | 1 | 5 | 1 | 2 | 2 |
| CTS | 15 kg payload | 6 | 4 | 4 | 4 | 3 | 2 | 0 |
| CTS | 165 N force | 0 | 0 | 4 | 5 | 1 | 3 | 1 |
| CTS | 48 N·s impulse | 1 | 7 | 7 | 1 | 1 | 1 | 0 |
| MoE | 50% motor loss | 8 | 8 | 8 | 0 | 0 | 0 | 0 |
| MoE | 60% motor loss | 8 | 2 | 2 | 6 | 1 | 2 | 0 |
| MoE | 15 kg payload | 8 | 8 | 8 | 0 | 0 | 0 | 0 |
| MoE | 165 N force | 0 | 3 | 8 | 3 | 1 | 2 | 0 |
| MoE | 48 N·s impulse | 1 | 7 | 7 | 0 | 0 | 0 | 0 |
| Each | 50% friction loss, 4 cm drop, sham (each) | 8 | 8 | 8 | 0 | 0 | 0 | 0 |

**Persistent derating exposes a later failure mode.** At 60% loss all
eight MoE no-ops passed at 135, then six fell at ticks 140–172. Fixed
`extend` saved all six and caused one new fall. For CTS it saved one,
while `boost` saved two that no fixed action could save. Conversely,
`boost` turned all four nominal CTS payload successes into failures.
On MoE under the push, `soft` saved two without harm, while `stance`
saved one and harmed three. These are exploratory individual contrasts.
The useful direction depends on the actor and disturbance. Training on
short outcomes alone could reverse the apparent ranking of conditions.

**Saturation alone does not explain the gap.** The extra paired uncapped
control had identical binary nominal outcomes for all 32 policy × motor
loss × draw pairs. At 50% loss, MoE exceeded a cap on zero of 8,000
continuation substeps and CTS on 507, all after the pulse interval.
At 60%, MoE exceeded a cap on 30/1,200 pulse-time and 600/6,800 later
substeps. CTS exceeded one on 390 and 708 respectively. These count
substeps with any excessive request and include passive steps after falls.
They cannot establish whether saturation precedes instability. On the
same nominal trajectories the mean leg gate off/on floor contact during
ticks 85–99 was 0.087/0.810 and 0.098/0.760 for CTS at 50% and 60%
loss, and 0.133/0.885 and 0.128/0.909 for MoE. Phase association did
not guarantee helpful correction.

## Reproduction

Use the pinned project environment and RoboGauge assets from
[the CC setup](../cc/PHYSICS.md). Start in the checkout root with the virtual
environment active and `.cache/cf/RoboGauge` available. Only reads are needed
there. Use a fresh output directory. The runner checks asset hashes on load.

```bash
export PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
out=$(mktemp -d)
python scripts/cda_physics.py run cts "$out/cts.csv" &
cts=$!
python scripts/cda_physics.py run moe "$out/moe.csv" &
moe=$!
wait "$cts" && wait "$moe"
python scripts/cda_physics.py audit
python scripts/cda_physics.py summary "$out/cts.csv" "$out/moe.csv" --actions
```

The [script](../../scripts/cda_physics.py) assigns eight draws per condition.
The key is 11,000,000 + 100 × family index + replicate, both indices zero
based. Family order is motor loss, payload, sustained force, impulse, friction
loss, support drop and sham. Each key fixes speed (0.45–0.85 m/s), onset
(tick 75–79) and bearing for both policies. The motor draws repeat at 50%
and 60% loss. There are 56 distinct draws and 64 conditions per policy.
The six historical physical levels come from [calibration](../../results/cc/levels.json).
The extra 60% stress point is exploratory. The audit also uses 11,000,999.

Both CPU runs completed with 960 continuation rows each. All 128 restored
no-ops matched uninterrupted executions exactly in integration state, model
parameters, policy memories, observation history and scores. Including
the independent nominal runs, collection used 2,265,600 physics steps.
The runner checked measured torque against the clipped formula below for
every continuation substep. The separate audit passed for both policies
using XML sensors, independent JIT instances, mid-pulse restoration,
return to nominal and restoration after changing mass. CSV SHA-256 digests
on this host were

```text
a95b5b6af2c3182913013028ce42f4c958162070aa770046d0d0fb1c9c61de54  cts.csv
b4de907969d18e30b21f0c4d5444151ed62ed9fc123b367f23df62f523cf0b6a  moe.csv
```

## What the controller can use

Both Gym exports consume 45 float32 entries per tick, keep five frames
oldest first and run once per 20 ms. In order, the inputs are body gyro
× 0.25, body-frame world down, requested velocity and yaw scaled by
(2, 2, 0.25), joint offsets from the float32 defaults, joint rates × 0.05
and the **previous executed normalized position action**. A chooser could
receive the preceding nine executed input frames and the current frame
before choosing. The action mapper then receives the current frozen output.
No random key, disturbance, onset, motor gain, contacts, base translation,
velocity, future score or MoE hidden output enters this mapping. Contact
labels in the audit and base velocity in the score are evaluation-only.

CTS returns a tensor. MoE returns the action tensor plus auxiliary outputs.
Each branch infers its own actor on its own history. The physical mapping
of both exports is identical in FL, FR, RL, RR order with hip, thigh, calf
within each leg. For a radian correction `d` to actor output `a`, send
`a_exec = a + 4 d`, hold `q_target = q_home + 0.25 a_exec` and feed
`a_exec` back in the next frame. Torque clipping acts downstream. It does
not redefine the target, and a torque measurement cannot substitute for
this previous action. Command pulses instead alter the actual actor input,
including its history. The scoring goal always remains the original speed.

The historical XML names motor default classes without assigning them
to its motor elements. Their caps were inactive. For this comparison all
arms, including warmup and no-op, use MuJoCo control limits of ±23.7,
±23.7 and ±45.43 N·m per leg, **before** the motor gain. For each 2 ms
substep the expected delivered torque is

```text
u = 20 (q_target − q) − 0.5 qdot
tau = g clip(u, −L, L)
```

Here `g = 1` except after a motor-loss onset, when `g = 1 − loss`. This
models derating of maximum torque and small-signal gain together. A fixed
force ceiling applied after gain would define another experiment. These
limits are a simulator assumption, with no speed, voltage or thermal model.

## Matched branches

At tick 85 restore the complete common checkpoint for each alternative.
It contains integration and warm-start state, changed model parameters,
remaining external force, platform pose, clocks, both JIT histories,
executed targets, input history and accumulated scores. Every pulse
runs through tick 99. Ticks 100–184 use the same original policy, with
the resulting physical state and history. No second intervention or
memory reset occurs. The [historical endpoints](../cc/PHYSICS.md) at
135 and 185 require survival and tracking over the preceding 25 ticks.
Failure is absorbing. Power is disconnected from the following substep.
Early failures contribute no saves.

The fixed bank contains no-op, four command changes, four joint pulses
and three feedback laws (`catch`, `level`, `brace`). The three new
actions form a size-matched comparison to that feedback subset. At each
control boundary compute the actor-specific PD demand in N·m directly
from the observation `x` and unmodified current actor output.

```text
u0 = 5 a − 20 x[9:21] − 10 x[21:33]
extra = sign(u0) min(k |u0|, 4, max(0, L − |u0|))
d = extra / 20
```

`soft` uses k = 0.25 and `boost` uses 0.75. For `stance`, multiply
0.75 by the leg's `clip(u0_calf / 8, 0, 1)` to concentrate assistance on
suspected loaded legs. This is a proxy. Identical dimensionless fractions
give distinct physical offsets for CTS and MoE because their outputs and
gait histories differ. No policy receives another policy's inferred action.

## Analytic limitations

- At a fixed state, exact unsaturated recovery of nominal torque after
  derating would require `extra = (1/g − 1) u0`. At 60% loss this is
  1.5 times the original demand. The ±0.20 rad joint budget can add at
  most 4 N·m before gain, or 1.6 N·m delivered at this loss. Even perfect
  gain knowledge cannot restore demand above `g L`. The demand changes
  over ten substeps with a held target. A controller can also move into
  a different gait, so this bound alone cannot predict recovery.
- A stance proxy can confuse swing acceleration and load. Added torque
  might oppose a useful leg retraction. A constant extension can instead
  change posture and leverage. Neither mechanism follows from a higher
  success count alone. Ground reaction, slip, and future disturbance
  duration are unobserved by the mapper.
- A 300 ms pulse ends 1.2 s before the full scoring window starts.
  Temporary improvement can disappear under persistent loss. Contacts
  and friction bound horizontal impulse, even when joints have spare
  torque. Integrated velocity error, yaw and attitude can each cause a
  miss without a fall. The metric also omits heading displacement.
- For the 15.206 kg unloaded XML model on the 0.4 foot material, a
  foot-only Coulomb estimate gives about 59.7 N horizontal force averaged
  over a period with equal initial and final vertical momentum. A 165 N
  push for 0.60 s supplies 99 N·s. Opposing that impulse alone would use
  about 1.66 s at this traction scale, even starting at onset. The final
  scoring window opens 1.62–1.70 s after onset. A 48 N·s impulse needs
  about 0.80 s by the same estimate. This explains why perturbations with
  the same nominal probe time can have very different recovery windows.
  The estimate ignores other contact geometries, compliance, transient
  vertical momentum, changing heading and gait. The endpoint measures the
  base in body coordinates, so this calculation is not an impossibility proof.
- A success oracle uses future information. Adding candidates can only
  increase its coverage and can still hurt a real selector. A ceiling
  limits additional successes independently of intervention quality.
  The scheduled timing, clean sensors and tiny sample prevent claims
  about disturbance detection, field performance or statistical superiority.
