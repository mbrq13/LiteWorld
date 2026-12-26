# First-probe authority and paired inference

[`liteworld.cc.stats`](../../src/liteworld/cc/stats.py) implements the
[protocol](PROTOCOL.md), [sampling lock](SCHEDULE.md) and
[contrast rules](CONTRASTS.md). It accepts arrays in memory and returns
ordinary Python values. It loads no actors, simulates no trajectories and
writes no files.

## Validation decision

Pass the complete result of `screen.collect` for split 3, one locked level
per perturbation, 48 keys per family and `screen.ALL`. For example, with
that table already in `d`,

```python
from liteworld.cc import stats

report = stats.authority(d)
bank = report["bank"]
for name, lib in report["libraries"].items():
    gain = lib["pooled"]["gain"]
    print(name, gain["success"]["mean"], gain["utility"]["lo"], lib["passed"])
```

The input has 288 distinct scenario keys and 576 controller trials. Each
trial has `key`, `kind`, `level`, `c`, `early`, `steps`, a 10 × 45 history
`x`, and 13 × 8 `short` and `full` tables in the original action and field
order. The function checks both controllers exactly once per scheduled
key, common commands and onsets, family levels, shapes, finiteness, step
counts and consistency of failure times, early flags, survival and success.
Row order is arbitrary. Invalid input raises `ValueError`. The synthetic
tests check the pinned schema against [screen.py](../../src/liteworld/cc/screen.py).
Bare arrays cannot identify a permutation of action columns or verify the
external level lock. Preserve the collection manifest and locked levels.

1. **Discrimination** requires at least two perturbation families with
   20–80% frozen sustained success inclusive, averaged across controllers,
   and at most 10% early failure pooled over all trials. See
   `discrimination.in_band`, `early` and `passed`.
2. **Library qualification** uses the tick-185 utility maximizer among
   no-op and the actions of each library separately. An exact tie goes
   to the first column, with no-op first. A failure before tick 85 forces
   no-op for every choice and control, contributing zero gain. Keep every
   key and all six perturbations. Require mean sustained success gain
   ≥ 0.05 and a **strictly positive lower two-sided 95% paired percentile
   bound on utility gain**. With this design at least 29 net saves in
   576 trials are required. The success interval is descriptive.
3. **Authorization** requires discrimination and at least one qualifying
   library. Only then is `passed` true and `bank` the ordered union of all
   qualifying libraries after index 0. Otherwise `bank` is `[0]`.
   `qualifying` lists library results independently of discrimination.
   `actions` maps global indices to names. `union` provides a separate
   report only when multiple libraries are authorized.

This is hindsight headroom for a single intervention. Choosing after
observing all futures is optimistic. The intervals screen four libraries
without multiplicity adjustment. Success dominates the utility formula,
and abstention guarantees nonnegative oracle utility gain. The two
qualification conditions therefore offer little independent evidence.
Neither measures a predictor's ability to realize the gain.

## Reading the evidence

`frozen`, each entry of `libraries` and any `union` report contain `pooled`,
`by_controller`, `by_kind` and `cells[kind][controller]`. The balanced
design gives each family and controller equal weight in pooled means.

- `n` counts controller trials. `reachable` excludes early failures.
  Frozen `before_onset` is a subset of `early`. `after_decision` counts
  first failures at or after tick 85. `mean` covers every trial.
  `conditional` and `conditional_gain` are simple means over reachable
  trials in that slice. Undefined means and rates are JSON null.
- `gain` contains paired intervals for selected minus nominal outcomes.
  `success` is sustained tracking with survival, `survival` counts all
  survivors, and `error` is raw mean terminal planar error in m/s.
  `energy` is full-trajectory absolute work in J and `tilt` is maximum
  inclination in radians. Positive differences mean increases even for
  costs. `utility` uses the stored `return`, including absorbing costs and
  the intervention charge. See [scoring conventions](PHYSICS.md).
- `saved` and `lost` count changes in sustained success. `overlap[a][b]`
  counts the same (key, controller) trials saved by both libraries.
  `saved_by_any` counts distinct trials saved across all four, including
  libraries that missed the gate. `action_counts` follows each library's
  `actions` indices and includes reachable abstentions. `interventions`
  excludes no-op and `intervention_rate` divides by `reachable`.
- `controls.fixed_gain` gives unconditional gains for always taking each
  named action when reachable. `best_action` maximizes mean utility,
  including no-op, globally and separately in `controls.by_controller`.
  `best_per_controller_gain` averages the latter choices.
  `frequency_matched_gain` weights those fixed-action gains within each
  controller by its oracle frequencies among reachable trials, including
  abstentions, then averages controllers. A controller with no reachable
  trials contributes zero gain. These are in-sample, state-independent
  comparisons on matched histories.

### Horizon sensitivity

`horizon.short_gain` compares the tick-135 winner with no-op at tick 135.
`full_gain_of_short_choice` scores that same winner against no-op at tick
185. `regret` subtracts the latter gain from the tick-185 oracle gain.
All three have unconditional paired intervals. `conditional_regret` is
mean regret on reachable trials. The two scores use different terminal
tracking windows.

`ranking` compares actions only within a reachable trial. A change in
first maximizer (`winner_changed`) can cost nothing on a tie. `suboptimal`
counts strictly positive regret. Both rates use reachable trials.
Top-tie counts refer to trials with multiple maximizing actions. For all
unordered candidate pairs including no-op, count concordant, reversed,
tied only at short, tied only at full and tied at both. `strict_agreement`
is the concordant fraction of pairs ordered strictly at both horizons.
`tau_b` divides concordant minus reversed by the geometric mean of the two
counts of strictly ordered pairs. Counts pool within-trial comparisons
without ever ranking across trials.

## Reusable inference

`stats.paired(delta, keys, kinds)` takes nonempty aligned flat vectors of
finite numeric paired differences, integer or string scenario IDs and
perturbation names. Each key belongs to one family. Form differences on
matched observations before calling. Repeats are averaged within key, so
supply a balanced set of controllers and seeds per key for equal weighting
of those factors. The result conditions on the supplied fits.

The estimate averages key means within each family and gives each family
equal weight regardless of size. Sort keys and family names, then use
NumPy `default_rng(9401)` to draw 10,000 replicates, sampling whole keys
with replacement within family at its original key count. Return the
point estimate `mean`, linear percentile bounds `lo` (2.5th), `hi` (97.5th)
and `upper95` (95th). The authority report reuses blocks of draw counts
across aligned metrics and libraries.

For sham, count each independent key once as harmed if **any** matched
controller and seed loses a success. `stats.harm_upper(harmed, n)` returns
the exact one-sided 95% Clopper–Pearson upper bound for integer counts
with 0 ≤ harmed ≤ n and n > 0. With zero harms it is
`1 - 0.05 ** (1 / n)`, with all harmed it is 1, and otherwise it inverts
the binomial CDF at 0.05 by bisection in log probability. The sham limits
are 0.02 for this probability and 0.03 m/s for `upper95` of the paired
**increase** in tracking error. Both must hold.

## Synthetic checks

Run `python -m pytest -q tests/test_cc_stats.py` from the repository root
using the project environment and [single-thread settings](PHYSICS.md).
The fixtures construct metric tables directly. The manifest test imports
the screen definitions without running a simulator.

On the local CPU with one thread, five timed calls on `all_passing()`
had a median wall time of 1.20 s for `authority` (576 trials, all four
libraries plus union, 10,000 draws). For `paired` on 1,728 rows repeating
each trial three times the median was 0.058 s. A separate first call after
loading the synthetic fixture via `runpy.run_path("tests/test_cc_stats.py")`
peaked at 6.0 MiB of additional traced allocations. The Python process
peaked at 52 MiB RSS including the fixture, NumPy and pytest. Measurements
exclude data collection, simulator imports and JSON encoding.
