# Can a phase-dependent joint sweep rescue additional Go2 trials?

This [development search](../../scripts/cda_alternative.py) tests one
extension to the clipped [physics diagnostic](physics.md). The target
is a nominal failure with **no successful fixed action** and at least
one successful sweep. Such a case establishes incremental authority on
that draw. Success shared with the fixed bank does not count as incremental.

**The sweep added zero MoE rescues and one CTS rescue.** On MoE the two
banks rescued the same eight of ten nominal failures. There were only
two remaining opportunities after the fixed bank, push keys 113000001
and 113000003. Neither bank recovered either one. That is limited evidence
for further expansion of this particular action family.

| Actor and disturbance | Draws | Nominal successes | Fixed saves | Sweep saves | Additional sweep saves |
|---|---:|---:|---:|---:|---:|
| MoE push | 8 | 2 | 4 | 4 | 0 |
| MoE motor loss | 4 | 0 | 4 | 4 | 0 |
| CTS push | 4 | 0 | 2 | 2 | 1 |
| CTS motor loss | 2 | 0 | 1 | 1 | 0 |

All four MoE motor-loss no-ops met the short endpoint and fell at
ticks 145–167. On the ten MoE nominal failures, 23 of 80 individual
sweep branches succeeded. On the two MoE nominal successes, seven of
16 sweep branches failed, all on push key 113000006. Only sweep 4
preserved that success. Thus the eight hindsight rescues cannot be
read as the expected gain of a deployed intervention.

## A closer look at paired outcomes

On CTS push key 113000002, nominal tracking error was 0.594 m/s. The
best surviving fixed action reached 0.411 m/s. Sweeps 0 and 3 reached
0.340 and 0.133 m/s, below the required 0.35. Both also met the attitude
and yaw criteria. Five of the other six sweeps fell. On the same key MoE
already succeeded nominally at 0.237 m/s and all eight sweeps succeeded.
The same exogenous draw need not produce equally recoverable actor states.

On MoE push key 113000001 the best surviving fixed action (`crouch`)
missed by only 0.00164 m/s. The best surviving sweep reached 0.403 m/s.
The binary endpoint makes near-misses indistinguishable from falls.
Failure of these candidates cannot establish a physical impossibility.

## Design

The two challenges are a 165 N horizontal push for 0.60 s and a persistent
60% reduction of motor gain. These exposed different MoE failures in the
earlier development diagnostic. The schedule uses new 113-million keys.
For index i from 0 through 7, run force key 113000000 + i and, at even i,
motor key 113010000 + i/2. For i below 4 do both cases applicable to MoE,
then the same cases for CTS. Later indices are MoE only. Stop at the time
budget, keeping every complete policy and key pair in order. Outcomes play
no role in that ordering. This targeted sample cannot estimate deployment
prevalence or the effect over a wider mix of challenges.

Each actor runs at 50 Hz. The released sensor features, scaled joint rates
and actual actor output give the calf PD demand in N·m. Each leg gets its
own continuous phase proxy `z = 2 clip(demand_calf / 8, 0, 1) − 1`. A
positive proxy suggests a loaded leg. The hip and thigh offsets change
direction between loading and unloading. A separate signed extension
component changes both thigh and calf angles. The eight candidates use
all sign triples `(h, p, e)` in lexicographic order starting at (−1, −1, −1).
For each leg the joint target offsets in radians are

```text
hip   = 0.14 h z
thigh = 0.12 p z − 0.08 e
calf  = 0.16 e
```

The maximum offset is 0.20 rad. Apply each candidate for ticks 85–99.
Recompute its offsets on each tick from that actor's own history and output.
Add four times the offset to the normalized actor action and retain that
executed target in the next frame. Neither actor gets contact labels,
push bearing, motor gain, base velocity nor future outcomes. This is a
three-parameter feedback family, with no estimated inverse dynamics or
claim that the phase proxy measures contact exactly.

The fixed bank contains the same no-op and eleven command, joint and
feedback alternatives as the prior diagnostic. All twenty continuations
restore the common tick-85 checkpoint, including the warm start, actors,
model parameters, ongoing push, previous action and score history. After
the pulse the same actor continues without reset or further intervention
to tick 185. A qualifying branch must survive and track the original
goal over the last 25 ticks. The short endpoint at 135 is logged only.
Early failure would force no-op. The runner checks the restored no-op
against uninterrupted execution, including integration state, model
parameters, memories, history and scores. All branches use limits of
23.7, 23.7 and 45.43 N·m per leg before gain, verified against delivered
torque at each 2 ms continuation step.

## Search versus deployment

**The candidate laws are causal. The choice among them is privileged.**
This search replays the full future of each candidate from the exact
hidden state and reports the union of successes. A deployed controller
would get one trajectory and would have to choose or abstain at tick 85
using policy observations alone. It could not try all candidates and undo
a bad one. Extra coverage also benefits from eight additional attempts.
No selection rule, sample-efficiency gain or safety improvement follows
from this comparison. Individual branch wins and harms measure sensitivity
to this choice, with multiple correlated branches for each key.

## Reproduction

Start at the repository root with the pinned [CPU setup](physics.md).
Use a fresh CSV path. The script stops scheduling after 208 s and the
outer timeout caps total runtime. On a slower machine check the printed
keys for a truncated schedule. The summary can be regenerated separately.

```bash
export PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
out=$(mktemp -d)
timeout 235s python scripts/cda_alternative.py "$out/alternative.csv"
python scripts/cda_alternative.py "$out/alternative.csv" --summary-only
sha256sum "$out/alternative.csv"
```

The single-threaded run completed the entire schedule in 206.44 s
including interpreter startup (194.4 s from simulator setup through
collection). There were 18 exact no-op replay checks, no pre-probe
failures, 360 continuation rows and 408,600 simulated substeps including
prefixes and uninterrupted references. The CSV SHA-256 was
`594059ab20b212f763fd0996ae3de0c4d9126a36ac82110ad4bfb40d8c72dbf9`.
