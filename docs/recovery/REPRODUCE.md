# Reproducing the recovery experiment

Use the Python 3.10 environment in the [V3 installation instructions](../../README_V3.md) and run from the repository root. For this study only the pinned CTS150 assets from `python scripts/fetch.py` are required. RoboGauge scores are re-aggregated from the 72 original Single runs. The hardware run uses FP32 CUDA for fitting, CPU MuJoCo, one PyTorch thread per process and four simulation workers per job.

## Inspect without simulation

```bash
source .venv/bin/activate
python -m liteworld.cf verify
python -m liteworld.recovery verify
```

The first command audits V3. The second reconstructs paired outcomes, confidence intervals, acquisition budgets and diagnostic tables, checks the frozen protocol and trained files and verifies source hashes if data are present. [Lead search records](../../results/recovery/search.csv) contain one line per eligible nominal window and lead. The binary saved fields add a progress constraint to clear, which extends the original deadline by 500 ms. The ticks fields count live simulation ticks per search family, terminating at the first incident. See the [gate records](../../results/recovery/gate.json) for the independent decision sample.

## Regenerate

Use a fresh extraction for regeneration. Extract the V3 branch ZIP at the repository root or run the V3 generate stage. Extract the separate recovery dataset ZIP to reuse all new sources, or allow acquisition to generate them. The second command below reuses any available runs and the released checkpoints. The cumulative time limit covers all recovery stages invoked by that command.

```bash
python -m liteworld.cf generate
python -m liteworld.recovery all --hours 24
```

For independent optimization, run the isolated refit script below from the root after preparing assets and V3 branches. It shares only the environment, inputs, previous study and datasets with the main working tree. Rerunning resumes under `.cache/recovery/refit`. No original scores or weights are overwritten.

```bash
bash scripts/refit_recovery.sh 24
```

For individual stages append one name to `python -m liteworld.recovery`.

| Stage | Purpose |
|---|---|
| oracle | Independent feasibility gate, historical lead search and RoboGauge means |
| forensics | Exact six-branch replay and one-factor disturbance removals |
| continuation | One-second post-terminal sensitivity check on 33 historical clearance failures |
| acquire | Guard roll-ins, CEM proposal capture, acquisition and audit |
| train | FP32 paired adaptation, checkpoint selection and calibration |
| baseline | Repeat Guard, V2-R and frozen V3 direct overlay |
| routes | Six extra route feedback policies, used only in the oracle |
| control | Evaluate three acquisition arms and three fits |
| predict | Score held-out proposals with partial and full fits |
| residual | Fresh exploratory test of bounded leg extension on Guard |
| report | Recompute tables and figures |
| verify | Reconstruct numerical comparisons and check artifacts |

Simulation resumes by episode. Training resumes by epoch using the optimizer, current and best states, log and epoch-specific RNG. Raw episode files and optimizer states are local caches. The release contains the selected networks. The first two studies have additional integration-test dependencies detailed in their READMEs. Run `pytest -q tests/test_recovery.py` with the simulator assets and acquisition files for the new tests.

## Data contract

Each `datasets/recovery/<seed>.npz` is a single independent Guard source. Load with `numpy.load(path, allow_pickle=False)`. The JSON task includes exogenous events, geometry and friction, mass, inertia and actuator effectiveness. These are simulator inputs only. At each 100 ms boundary, integration, memory and last store MuJoCo state, TorchScript history and previous joint action. The history feature x contains ten 48-channel sensor/action rows followed by three pooled 10×10 depth images. Observation units and the inherited loss are documented in [V3](../cf/DATA.md).

Proposals have shape (T,49,6,3). Index zero is the elite mean returned by Guard and the rest are its final CEM population, truncated to six ticks. Weights and scores are pre-query state priorities and candidate utilities, risk and disagreement. Each arm indexes five times with its t suffix and four candidates per time with i. The y suffix stores (5,4,6,15) outcomes. Each valid row contains nine state channels, instability/fall/contact flags, two displacement channels and a validity flag. The simulator continues until the sixth tick to equalize cost. Records after a fall are zeros and excluded from the loss. Validation and predictive test contain only the uniform arm. The [manifest](../../results/recovery/manifest.csv) repeats the file hash across arms for shared training sources.

Each training arm is charged 50 times (4 settling ticks + prefix length + 5 × 4 × 6 ticks) per source. Prefix computation is shared in actual execution. The original V3 fits, Guard and V2-R are sunk costs. The experiment estimates incremental value conditional on those priors. Matched physics and optimizer steps do not imply matched valid labels or equal wall time. A production implementation of uniform and focus could skip committee inference. There is one acquisition draw and three paired optimization seeds per size and arm.
