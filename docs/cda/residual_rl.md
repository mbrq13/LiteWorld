# Continuous residual baseline for the capped early-force pilot

**Status — completed CPU pilot.** The comparison uses
the scoped single-decision [early-force design](../../src/liteworld/campaign/early_force.py)
from `558b7e2`. It does not authorize the separate four-family pilot or a
final evaluation. There is no split 103 input, final split option or access
to saved branch rewards in [the script](../../scripts/cda_residual_rl.py).

Three fits used 1,548,160 training and 366,950 validation physics steps.
Pooled recovery changed by 0.00 points [−1.39, 1.39] versus frozen and
0.35 points [−3.82, 4.51] versus the scoped paired learner. Force coverage
was 24/288 decisions and nominal coverage was 1/192. There were no
nominal harms on 32 independent keys. The 8.94% one-sided upper bound
cannot establish the 2% nominal margin. The paired comparison verified
frozen outcomes and pre-action histories.

## What the policy learns

This is episodic residual policy gradient with one action per episode, a
contextual bandit. It requires new on-policy simulation. The frozen Go2
actor still runs at 50 Hz. The residual decides once at tick 82, lasts
15 ticks (82 through 96), and leaves ticks 97 through 204 to that actor.
The [capped simulator](../../src/liteworld/campaign/physics.py) retains its
pre-gain torque limits and absorbing fall behavior. Both CTS and MoE use
the same residual weights within each fit.

1. Use the same causal 10 × 45 history as the paired behavior model.
   Standardize using live force training frames with SD floor 0.03, clip
   at ±6, average each consecutive five-frame block, flatten, divide by
   √90 and append a bias. The 91-vector φ includes previous executed actions.
   No controller ID, force level, onset, direction, event flag, simulator
   state or branch outcome enters the policy.
2. Initialize **every** coefficient in the 91 × 2 matrix W to zero.
   The deterministic action at initialization leaves the original targets,
   actor history and intervention count unchanged. During training, draw
   ε from a standard bivariate normal and branch from the same snapshot at
   z± = Wᵀφ ± σε with σ = 1. Exploration is nonzero from the first batch.
3. Set (h, e) = z / (1 + ‖z‖₁). Add (0.15 h, −0.10 e, 0.20 e) radians
   to hip, thigh and calf on every leg. This stays within the convex hull
   of the four fixed joint pulses. The step hook adds four times the offset
   to the fresh normalized base action, sends the updated target to the
   usual PD loop and preserves the executed action in the next input.
   Torque clipping, contact and passive failure may reduce delivered effort.
   Logged offsets measure target changes. Actual torque can differ.
4. Restore simulator and policy memory independently for each sign.
   Use only the binary sustained recovery reward R at tick 205. The
   simulator passes through tick 145 for parity with the collector.
   A fall fails recovery. The final 25 ticks require mean planar tracking
   error ≤0.35 m/s, mean absolute yaw rate ≤0.6 rad/s and minimum upright
   cosine ≥0.85. For the two antithetic samples the average Gaussian
   score-function gradient is φ εᵀ (R+ − R−) / (2σ). This estimates the
   gradient of expected success under exploration, while deployment uses
   the mean latent action. Apply minibatch gradient **ascent** at rate 1,
   batch size eight, two shuffled epochs, one independent RNG per seed
   (11, 29, 47). Equal rewards give zero gradient. If no pair differs,
   the deployed policy stays exactly frozen. No critic, reward shaping,
   trajectory replay, hyperparameter search or validation feedback.
5. Gate the deterministic action by its maximum absolute joint offset.
   Use a strict cutoff at the larger of the training sham maximum and
   the live force training 70th percentile (`higher` interpolation).
   This mirrors the paired selector's training coverage rule with a
   different score. Early failures always abstain and count in evaluation.
   Large offsets need not predict improvement. Neither procedure fixes
   actual validation coverage or guarantees safety.

## Paired comparison and resource accounting

Use the same development splits 115 for training and 116 for validation.
Each contains 48 force keys cycling 170, 185 and 200 N and 32 nominal
keys at offset 10,000. Pair each key across both controllers. Use the
campaign's development setup, including randomized command, onset and
direction. Freeze all fits and cutoffs before constructing validation
prefixes. The script compares to a matched frozen continuation and checks
uninterrupted frozen replay for one key per controller and family.

One prefix costs 820 physics steps, one continuation 1,230 and one full
episode 2,050. These upper bounds include all three fits and assume no
early falls. Count actual simulator steps separately from optimization.

| Work | Residual policy gradient | Early-force paired selector |
|---|---:|---:|
| Force training on 96 controller rows | 96 × (820 + 12 × 1,230) = 1,495,680 | 1,495,680 |
| Sham training on 64 rows | 64 × 820 = 52,480 | 64 × (820 + 12 × 1,230) = 997,120 |
| Validation on 160 rows | 160 × (2,050 + 3 × 1,230) ≤ 918,400 | 2,492,800 |
| Additional uninterrupted no-op checks | 4 × 2,050 = 8,200 | 40 × 2,050 = 82,000 |
| Total maximum physics steps | **2,474,760** | **5,067,600** |
| Updates per fit | ≤24 | 320 |

The force row budget matches in aggregate. The selector shares a 12-way
bank (one frozen, 11 active) across all fits and other comparators. The
residual takes four stochastic actions per live force row per fit, up to
1,152 active training samples across fits. Its only calibration input from
sham is the history. The selector collector simulates the full sham bank
and checks one replay per eight-row shard in both splits. Existing selector
data have zero marginal rollout cost if already collected. These counts
describe the cost of independent collection.

At validation the residual shares frozen tails on abstention. Each nonzero
choice adds one tail and at most 15 scheduled correction ticks (150 PD
substeps), just like an active fixed pulse. The selector also has command
and feedback actions. The residual can interpolate joint pulses but cannot
modify commands. This comparison changes action support, supervision and
model capacity. It cannot isolate the effect of RL alone.

Use `summary.json` for actual step counts, number of exploration samples,
applied counts by family and seed, paired recovery, charged and uncharged
utility, seed SD and nominal harms. Divide applied counts by 96 force or 64
nominal rows per fit. Compare `decisions.csv` with the paired arm's CSV on
the full (key, controller, seed) product after checking frozen scores and
histories against the same simulator revision. Compare `history_sha256`
to SHA-256 of each selector shard's C-order float32 history bytes.
For residual rows `action`
is an indicator and the thigh offset is −0.5 times `calf_rad`. For selector
rows use `action != 0`. Report both rates and their difference, alongside
saves, harms, per-controller effects and paired key intervals. Use the
same frozen baseline for both. Do not tune a cutoff on validation to
equalize counts. The training logs and policy files retain all sampled
actions, rewards, normalization, weights, threshold, update count and
number of discordant pairs. With only 32 nominal keys, even zero observed
harms cannot certify the campaign's 2% bound.

## Commands

Run at repository root in the prepared environment. The synthetic check
uses a stub actor and a recorded target in place of physics, with the real
control loop. It checks gradient sign, zero initialization, bounded offset
mapping, pulse expiry, executed action feedback and split separation.

```bash
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
python scripts/cda_residual_rl.py --check
ruff check scripts/cda_residual_rl.py
ruff format --check scripts/cda_residual_rl.py
```

The following queue job requires the integrated campaign modules
and pinned RoboGauge assets. Reserve one CPU worker for up to 45 minutes.
At an assumed 2,000 physics steps/s the rollout ceiling takes about 21
minutes, excluding overhead. Actual runtime remains unmeasured.
Use a new output directory, no automatic retries, and account
for interrupted work. Progress is recorded per update and validation row.

```bash
python scripts/cda_residual_rl.py --pilot runs/cda/residual-early-force
```
