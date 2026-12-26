# Controlled advantage learning

These settings are prospective. The authority gate and split rules in
[PROTOCOL.md](PROTOCOL.md) apply before any pilot or fit. The coordinator
controls the gate, data collection, split manifests, update budgets, model
selection, aggregation and GPU scheduling.

## Data and model contract

`liteworld.cc.learn.fit(data, kind, seed, steps, device)` returns a single
PyTorch predictor. Supply aligned NumPy arrays, one row per decision state.

| Field | Shape | Meaning |
| --- | --- | --- |
| `x` | N × 10 × 45 | Raw policy inputs, oldest first, ending at the current decision |
| `c` | N | Controller ID, 0 for CTS100 or 1 for MoE-CTS137 |
| `y` | N × A | Absolute utility of each matched branch, including intervention costs |
| `success` | N × A | Binary sustained recovery of each branch |

Column 0 always means no-op. The remaining columns identify a fixed action
library. Use the same ordered action manifest across training, calibration,
checkpoints and deployment. The API checks dimensions but cannot detect a
permutation of equal-sized libraries or overlapping scenario keys.

Only the observation history, controller input and fixed candidate identity
enter the predictors. The caller must truncate histories at decision time,
keep scenario keys disjoint across splits and pair returns at the same state
and horizon. Rebuild the second history from the executed first choice.
Outcomes are training targets and calibration labels. Neither simulation
state nor future observations, disturbance metadata or labels enter inference.

## Locked predictors and update budget

Compute one mean and population standard deviation per feature over training
rows and their ten frames. Floor the standard deviation at 0.03 and clip the
standardized inputs to ±6. The feedforward encoder flattens the history and
uses a 450-to-96 linear layer with SiLU. The recurrent encoder uses the final
hidden state of a single 96-unit GRU, starting from zero for each row. Append
the controller code (−1 or +1), then use a 64-unit SiLU layer and a linear
output layer with candidate-specific outputs. The code is fixed at zero for
`standard` and for any fit trained on one controller. A single ID provides no
evidence of a controller effect. Keep this mask and all source statistics
frozen for transfer.

Let `d[a] = y[a] - y[0]`. Paired models predict only nonzero action columns
and prepend an exact zero at inference. Losses average over rows and the
relevant columns.

| Kind | Training objective and score |
| --- | --- |
| `direct` | Mean squared error on paired gains d |
| `quantile` | Mean pinball loss on d at 11 midpoints (k + 0.5)/11 for k = 0,…,10. Average the outputs to approximate expected gain |
| `rank` | Paired mean squared error plus the weighted pairwise penalty below |
| `gru` | Recurrent encoder with the same target and loss as `direct` |
| `standard` | Controller-blind mean squared error on absolute y for all actions. Subtract predicted no-op return at inference |
| `risk` | Separate controller-conditioned binary cross entropy on 1 − success for every action. Return sigmoid failure probabilities, including no-op |

For `rank`, each pair with `y[i] > y[j]` contributes
`(y[i] - y[j]) * softplus((score[j] - score[i]) / 0.2)`. Include no-op,
count ties as zero, divide the sum by A(A−1)/2 and weight it by 0.1.
The squared error anchors the scores in utility units. Quantile heads are
unconstrained and can cross. Their mean is invariant to sorting and supplies
the same scalar decision interface as regression.

Use float32, AdamW at 0.002 (betas 0.9 and 0.999, epsilon 1e−8, weight decay
0.004), global gradient norm clipping at 2 and exactly `steps` updates.
Start from a fresh CPU initialization for each fit. A separate CPU generator
with the same seed shuffles all N rows without replacement each pass.
Split each permutation as evenly as possible into ceil(N/128) batches.
Each update uses every action for the selected rows. Identical row order,
seed and update count give identical minibatches across architectures.
Parameter counts and compute per update differ. There is no early stopping.

Lock the positive step count before each comparison. Use the protocol seeds
11, 29 and 47 independently. Compare the four paired pilots on architecture
selection keys by realized utility of the maximum score, breaking model ties
in favor of direct regression. The risk-only baseline minimizes predicted
failure. Use the first column on action ties. Match static and aggregated
budgets as specified in the protocol.

## Independent margin calibration

Freeze the selected utility and risk predictors. Each seed needs one fit per
predictor and no ensemble. Use `predict(model, x, c)` for each, obtaining
two N × A float32 matrices of gains and risks. Call
`calibrate(scores, risk, y)` on separate margin keys. Supply **one independent
state per row**. When a scenario key spans multiple policies or probes,
preassign one state per key without looking at outcomes, or calibrate separate
rules on independent rows within each prespecified group. Repeated branches,
probes, controllers and seeds from one key cannot increase the independent
sample size. Keep held-out, sham and transfer outcomes out of calibration.

1. Retain candidates whose predicted failure is at most 0.5 and no higher
   than predicted no-op failure. Always allow no-op, even above the cap.
   Pick the first maximum score among these actions **before** reading y.
2. Consider utility margins 0, 0.02, 0.05, 0.10, 0.20, 0.40 and 0.80.
   Intervene only when the proposed score strictly exceeds the margin.
   For each row record its selected action's realized gain over no-op,
   or zero on abstention. Unchosen outcomes never compete for the label.
3. For each margin compute the mean of those N gains, including zeros, and
   their sample standard deviation divided by √N. Subtract 2.5 standard
   errors from the mean to penalize uncertain gains across the fixed grid.
   Require at least 16 interventions and a strictly positive adjusted mean.
   Maximize the adjusted mean, preferring a larger margin on exact ties.

The returned JSON-compatible dictionary records the margin, risk cap,
action count, sample size, cutoffs and grid diagnostics. A null margin means
always abstain. This includes empty inputs, fewer than 16 selected states at
every threshold and no supported improvement. The mean is null for zero
rows and the standard error and adjusted mean are null below two rows.
Apply the saved rule with `choose(scores, risk, params)`, which returns one
integer action index per row with 0 for abstention.

The penalty measures empirical variability of the rule's realized gains.
It can be zero on constant samples and can miss rare harm. Risk estimates
can be wrong, and choosing among margins on the same calibration rows can
be optimistic. These are heuristics with **no formal safety, coverage or
improvement guarantee**. Evaluate closed-loop performance separately on
the protocol splits.

Use `save(model, path)` and `load(path, device="cpu")` for inference weights,
including the ID mask and training statistics. Use fresh checkpoint paths
under `runs/cc` and retain the action manifest, split, kind, seed, steps and
calibration JSON alongside each run. The checkpoint omits optimizer state.
