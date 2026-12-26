# Locked learning and evaluation schedule

Prospective after the severity lock and before validation outcomes were
examined. Fits are conditional on the authority screen. Fixed action order
and preprocessing follow [LEARNING](LEARNING.md). Every fit starts fresh.

* Use training replicates 0–79 per family with both controllers at tick 85.
  Run paired direct, quantile, rank and GRU pilots for 240 updates each
  with seeds 11, 29 and 47. Choose the best mean realized utility of
  argmax at tick 85 on all architecture-selection keys, averaging the
  three fits. Break ties in the above order. This ranks proposals before
  abstention. The winner is the only architecture used for aggregation.
* For replicates 80–159, collect second decisions at tick 105 on nominal
  trajectories and on trajectories induced by the corresponding winning
  first-round seed's unthresholded argmax. Use the same bank and return
  to the original controller after each candidate. Reuse identical
  roll-ins. Per arm and seed, charge each prefix and each branch once,
  even where replay is shared across arms. Include absorbing states at
  fixed sample volume and force abstention on failed trajectories. The
  absorbing state's intervention labels include the intervention cost.
* Combine the common first-round rows with exactly one set of second
  rows and refit for 480 updates. Thus static and aggregated comparisons
  share the pilot, sample volume and gradient budget. Fit a separate
  risk model per arm and seed on its own rows. The aggregate arm changes
  state collection only. Report raw and calibrated versions of each.
  Fit the two-by-two ID and target controls and the source-only transfer
  controls on static replay. Use source-only fits on the opposite gait
  with argmax, with the corresponding source fit also evaluated in domain.
* For margin calibration, use exactly one row per independent key.
  For replicate i choose policy i mod 2 and probe 85 if i mod 4 < 2,
  105 otherwise. Use nominal roll-in, enforce abstention after failure
  and use the same rows for all models. No sham or test outcomes enter.
  The calibrated second probe can thus suffer roll-in shift. The first
  round policy used for aggregation is a proposal policy. Its choices
  can differ from the deployed second-round conservative selector.
* Fixed heuristic uses the first available of catch, stop, extend, switch,
  on projected gravity horizontal norm above 0.18 or angular speed above
  1.5 rad/s in roll and pitch. The risk rule minimizes predicted failure.
  At both probes the reference request remains constant. Greedy diagnostic
  search optimizes each probe separately, using first the frozen tail and
  then the actual reached state. All selected actions use first-maximum
  tie breaking in bank order. Measure gain versus abstention, regret to
  the same-state maximum and missed positive gains on reachable probes.
  A false intervention has realized gain ≤ 0. Scores are compared before
  rounding. No gradient or calibration step may follow opening the test.

No residual RL or additional architecture search. Report a failed
generalization gate even if a secondary method looks favorable.
