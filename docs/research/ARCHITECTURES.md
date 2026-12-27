# Which recovery decisions can a small model change?

**Test the decision to intervene first.** Even an oracle restricted to the
interventions of the selected paired model could have gained at most **3.26
percentage points** on the archived four-family validation panel. The campaign
required five. A better ranking of actions on exactly those rows cannot close
the gap. A different head can change both *where* to act and *what* to do.

This is a retrospective analysis at `9862e7a` and a proposed development
study. The [negative campaign decision](../cda/DECISIONS.md) stands. No fits,
new rollouts or test estimates are reported here. Use fresh, disjoint
development splits for any new comparison. Keep 109–111 reserved.

## What the archived decisions rule out

The [capped authority screen](../../results/cda/authority_gates.json) found
fixed-bank hindsight gains of 24.61 points for CTS100 and 20.31 for MoE-CTS137
on split 103. The [selected policies](../../results/cda/pilot.json) on split 107
were `paired-behavior-0.3` and `risk-behavior-0.6`. Paired gained 0.78 points
[−0.65, 2.34] over frozen and trailed risk by 1.30 [paired minus risk −3.52,
0.78]. Those [intervals](../cda/pilot_outcomes_review.md) use 128 independent
keys. Each key contributes both actors and three fits.

I joined the locked choices to their own full branch outcomes by key and
actor. Each row below counts repeated trials. An opportunity requires no-op
failure and at least one successful alternative. Net is saves minus harms
against no-op. No sham rows enter this table.

| Who intervened | Trials | Opportunities | Paired net | Risk net |
|---|---:|---:|---:|---:|
| Neither | 591 | 84 | 0 | 0 |
| Paired alone | 57 | 21 | +6 | 0 |
| Risk alone | 100 | 44 | 0 | +13 |
| Both | 20 | 4 | 0 | +3 |
| All | 768 | 153 | +6 | +16 |

- Paired saved 14, harmed 8, skipped 128 opportunities and acted unsuccessfully
  on 11. Risk saved 29, harmed 13, skipped 105 and acted unsuccessfully on 19.
  Both chose the same intervention on 11 of the 20 overlapping decisions.
- Give an oracle permission to replace an intervention with *any* bank action,
  including no-op, while preserving every original abstention. Its gain is bounded
  by opportunities inside the original action set. For paired this is
  `(21 + 4) / 768`, for risk `(44 + 4) / 768 = 6.25%`. Paired would need at
  least 14 additional rescued trials outside that set even with perfect decisions
  inside it (`ceil(0.05 × 768) = 39`). These are sample bounds on mean gain.
  They imply nothing about passing the uncertainty criteria.
- The difference in net wins breaks down as −7 on exclusive interventions
  and −3 on shared ones. Those subsets depend on both fitted policies. This
  accounting cannot assign a causal effect to loss, threshold or act rate.
  In the separate [tick-82 force pilot](../../results/cda/early_force_errors.json),
  paired skipped 106 of 123 opportunities, saved 11, chose poorly on six
  and harmed 12. Simply lowering a margin could increase both saves and harms.

## What to learn from one live history

Keep the [fixed bank and cap](../../src/liteworld/campaign/physics.py), one
scheduled probe at tick 90, a 15-tick correction, the same frozen actor
after release and sustained recovery through tick 205. Use all 12 binary
outcomes from one restored state and actor memory. Exclude early failures
from fitting and normalization. They force no-op and count as failures for
all methods in evaluation. Never train on placeholder copies of a failed
no-op. Require the exact ordered bank for each live history.

Let `X` be the available history, `Y0` no-op success and `Ya` success under
alternative `a`. With `pij = P(Y0=i, Ya=j | X)`, the expected gain is

```text
E[Ya − Y0 | X] = p01 − p10 = (p01 + p11) − (p10 + p11)
               = P(Ya=1 | X) − P(Y0=1 | X).
```

There is no independence assumption. With accurate estimates all three
representations give the same risk-neutral decision, including abstention.
Subtracting a shared no-op probability changes the margin, never the order of
nonzero actions. Marginals alone cannot identify paired harm. For example,
equal success probabilities of 0.5 admit both perfect agreement and complete
disagreement, with respective harm probabilities 0 and 0.5. A separate harm
constraint changes the question and requires its own calibration and evaluation.

On split 104, 192 keys gave 382 live actor histories and two early failures.
The 4,202 live comparisons comprised 1,203 both-fail, 271 saves, 392 harms
and 2,336 both-succeed. Only 15.78% changed success. These comparisons
share baseline outcomes within histories. They are not independent examples.
A zero delta on every comparison would often match the label while missing
every save. A four-way classifier can also look accurate by learning agreement.

### Proposed heads on the same encoder

Use the [pilot GRU](../../src/liteworld/campaign/learning.py) with 46 inputs
(45 channels plus a zero identity slot), 48 hidden units and a 32-unit SiLU
layer. Counts include biases, exclude normalization buffers and omit unused
auxiliary modules. Each arm has its own last linear layer. The
[reference functions](../../src/liteworld/reset_learning/objectives.py)
implement the following flat outputs for 11 alternatives.

| Head | Outputs | Parameters | Training loss | Score for action a |
|---|---:|---:|---|---|
| `delta` | 11 | 15,755 | Mean squared error on signed `Ya − Y0` | Raw regression output |
| `marginal` | 12 | 15,788 | Binary cross-entropy on every success, including no-op once | `sigmoid(za) − sigmoid(z0)` |
| `joint` | 44 | 16,844 | Per-action cross-entropy, class `2 Y0 + Ya` | Four-way softmax, `p01 − p10` |
| `conditional` | 23 | 16,151 | Binary cross-entropy on `Y0` once and on each `Ya` in its observed baseline stratum | `(1 − b) u_a − b (1 − v_a)` |

Direct regression removes shared outcome variation when the outcomes are
strongly positively correlated. Its conditional target variance is
`p01 + p10 − (p01 − p10)²`. It pools both kinds of agreement and can predict
outside [−1, 1]. Leave scores unclipped for the primary comparison. The
marginal arm is the pilot failure-risk objective under logit sign reversal.
Include the pilot's absolute-success MSE with subtraction as a control if
attributing a difference specifically to the target under squared loss.

Independent four-way heads can disagree on the very same no-op probability
`p10 + p11`. Log its range across actions on each row. The conditional arm
shares `b = P(Y0=1 | X)` and outputs sigmoid vectors `u, v` for candidate
success given failure and success of no-op, respectively. **Only training**
uses the observed stratum. Scoring integrates over both possibilities.
The conditional fit has fewer examples per stratum. Compare its calibration
and decisions before inferring that sharing helps. Keep class weights uniform.
Dropping agreements estimates gain conditional on discordance and can reverse
the ranking when discordance rates differ.

## Deployment input contract

Follow [Sim.history](../../src/liteworld/cc/sim.py) and
[collection order](../../src/liteworld/campaign/authority.py). At tick `t`,
read the nine previous actor inputs and the current input **before** editing
commands, advancing actor memory or selecting an action. The only primary
input is this oldest-first `10 × 45` float32 history. Slices below are zero
based, end exclusive.

| Slice | Available at the probe |
|---|---|
| 0:3, 3:6 | Body angular velocity × 0.25 and projected down direction |
| 6:9 | Commanded planar velocity and yaw, scaled by (2, 2, 0.25) |
| 9:21, 21:33 | Joint offsets from home and joint velocities × 0.05 |
| 33:45 | Previous executed normalized position action, including any residual |

Use training-only population means and standard deviations with floor 0.03
and clip standardized inputs to ±6. Mask channels **after** normalization.
No family or sham flag, key, severity, bearing, onset, remaining force time,
true gain, contact, base translation or velocity, actor memory, MoE auxiliary
output, measured torque, future observation or branch label enters the
chooser. Use the early-failure flag only to enforce the simulator's absorbing
termination. Keep controller ID out of the primary arm. An explicit ID
ablation requires the identity to be known locally and cannot demonstrate
transfer to an unseen controller.

A causal physics ablation can use **nine completed transitions**. With
`x_i` the unstandardized frame and `a_i = x_(i+1)[33:45]`, derive

```text
demand_i = 5 a_i − 20 x_i[9:21] − 10 x_i[21:33]
response_i = x_(i+1)[21:33] − x_i[21:33]
```

Demand approximates the initial PD request before clipping and derating.
Response is an observed scaled velocity change. Neither identifies gain or
contact. Both are available by frame `i+1`. Stop at `i=t−1`. The actor's
current output is unavailable to this chooser. Calling the stateful actor to
obtain it would also risk advancing its history twice.

For an equal-size test, replace the 12 action slots at frames 2–10 by
their aligned prior demand and zero the first slot vector after scaling.
Compare with the same first-frame mask on raw actions. In a separate
contrast replace the rate slots at frames 2–10 by response, retaining the
initial rate. Fit feature scales on observed entries only. These deterministic
transforms test the representation of logged behavior. They add no sensor.
Require unchanged scores when metadata and post-probe records are altered
with the input fixed, and verify the exact history against an online prefix
before accepting a new collector. Check the last prior action with a one-tick
synthetic pulse to catch off-by-one errors.

## Falsification plan for fresh development keys

Freeze the bank, draw distribution, key groups, seeds, updates, comparator
selection and primary contrasts before acquisition. Keep fitting, margin
calibration (including sham), selection and one independent validation panel
disjoint by scenario. Use the same key order, training-only scaler, trunk
initialization and minibatches across heads within seed. A pilot-matched
starting budget is seeds 11, 29, 47, 320 AdamW updates, learning rate 0.002,
weight decay 0.004 and gradient norm cap 2. Disable auxiliary losses. Publish
all attempted arms, actual parameter counts and batch-one CPU timing including
preprocessing. Treat the following as separate tests.

1. **Does estimating the pair improve decisions?** Compare direct, joint
   and marginal heads on identical histories with a common chooser. For each
   fit use no-op score zero and first maximum. On disjoint calibration keys
   fix the cutoff at the maximum of zero, the higher 70th percentile of live
   perturbed maximum scores and the largest live sham score. Act only above it.
   This proposes one 30% ceiling for all three. Record which bound binds,
   achieved coverage, net recovery, saves and harms. A joint likelihood win
   with no decision gain does not support a policy advantage. If a joint
   advantage appears, check the shared-baseline conditional arm and a joint
   head with hidden width 21 (15,821 parameters) to test sensitivity to
   coherence and model size.
2. **Where did a gain arise?** Save the best *nonzero* proposal even on
   skipped live rows. Cross each model's binary act mask with each model's
   proposal on the same histories. A column comparison at fixed mask isolates
   proposal quality. A row comparison at fixed proposal isolates allocation,
   including frequency. Report the mask-specific oracle bound above, missed
   opportunities, wrong actions and harms. As a descriptive equal-count
   check, rank live perturbed histories within actor and fit by maximum
   nonzero score and take a fixed top 10% (round down, predetermined tie
   order). This uses the whole evaluation batch and may force negative scores.
   It cannot select a deployable rule. Include frozen, a training-chosen
   constant and a randomized mixture estimated on calibration actions and
   applied blind to sham status. If a benefit disappears at matched counts,
   the evidence for better targeting is weak.
3. **Does temporal structure matter?** Hold the head fixed, starting with
   delta. Compare the GRU with a flattened 450 → 34 → 11 SiLU network
   (15,719 parameters) and a last-frame 45 → 276 → 11 SiLU network
   (15,743). Mask all previous actions in the GRU, then test the aligned
   transforms above separately. A last-frame tie weakens the case for more
   history. A flattened-history tie weakens the case for recurrence. If the
   action mask does as well, avoid crediting explicit behavior. Report paired
   uncertainty for each difference. Wide intervals leave the question open.
4. **Could nuisance structure explain performance?** Compare a command-only
   input mask and a training control that permutes complete 12-label vectors
   across complete keys within family while keeping both actors together.
   Keep incomplete keys out of both sides of this permutation contrast. The
   shuffle preserves prevalence and action dependence while breaking the
   exact state match. Investigate leakage or reliance on group averages if
   performance persists. Compare held-out delta MSE, gain calibration for
   the proposed action and save/harm reliability for joint models alongside
   control outcomes. A better decoder, an oracle or lower prediction loss
   alone cannot justify deployment.

Lock any selected method and strongest deployable alternative before independent
validation. Use [whole-key analysis](../../src/liteworld/campaign/statistics.py)
within families, averaging actors and fits within key. Report controller and
seed effects, leave-one-seed-out sensitivity, sham key harms and added tracking
error, and charged and uncharged utility. Retain the [campaign gates](../cda/DECISIONS.md)
for any comparable claim, including positive lower bounds versus frozen for
each actor and pooled, a pooled gain of at least five points, nonnegative
seed means and a positive lower bound over the selected competitor. Small
sham screens cannot certify final nominal noninferiority. No proposed
diagnostic authorizes a final evaluation.

## Recheck without training

With the pinned environment, run
`CUDA_VISIBLE_DEVICES="" python -m doctest src/liteworld/reset_learning/objectives.py`
for synthetic objective checks. The following standard-library Python snippet
recreates the class counts and intervention overlap from the repository root.
The two booleans indicate paired and risk activity, respectively.

```python
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

root = Path("results/cda")
path = root / "development_replay.zip"
assert hashlib.sha256(path.read_bytes()).hexdigest() == (
    (root / "development.sha256").read_text().split()[0]
)
z = ZipFile(path)
bank = json.loads(Path("configs/cda_authority.json").read_text())["actions"][:12]

def panel(name, split):
    rows = {}
    for member in z.namelist():
        if not member.startswith((f"pilot/{name}/cts.", f"pilot/{name}/moe.")):
            continue
        for r in json.loads(z.read(member)):
            if r["family"] == "sham":
                continue
            k = str(r["key"]), r["controller"]
            assert k not in rows and r["key"] // 10**6 == split
            assert [b["action"] for b in r["branches"]] == (bank[:1] if r["early"] else bank)
            rows[k] = [b["success"] for b in r["branches"]]
    return rows

train = panel("train", 104)
assert len(train) == 384 and sum(len(y) == 12 for y in train.values()) == 382
print(Counter(2*y[0] + a for y in train.values() for a in y[1:]))
valid = panel("validation", 107)
assert len(valid) == 256
arms = ["paired-behavior-0.3", "risk-behavior-0.6"]
choices = {}
for d in csv.DictReader(io.TextIOWrapper(z.open("pilot/validation_decisions.csv"))):
    if d["family"] != "sham" and d["arm"] in arms:
        k = d["key"], d["controller"]
        i = k, d["seed"], d["arm"]
        assert i not in choices and valid[k][int(d["action"])] == int(d["success"])
        choices[i] = int(d["action"])
assert len(choices) == 1536
cells = defaultdict(Counter)
for k, y in valid.items():
    for seed in ("11", "29", "47"):
        p, r = (choices[k, seed, a] for a in arms)
        cell = cells[bool(p), bool(r)]
        cell.update(trials=1, opportunities=max(y)-y[0], paired=y[p]-y[0],
                    risk=y[r]-y[0], same=int(p == r))
for mask in sorted(cells):
    print(mask, dict(cells[mask]))
```
