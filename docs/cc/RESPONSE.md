# Decisions after independent review

The [outcome-blind review](REVIEW.md) examined revision 106c239.
This response was prepared after preflight, severity calibration and the
[post-fall diagnostic](AMENDMENTS.md), before validation comparisons.

1. **Gate and action mapping.** The collector only gathers evidence.
   The [study entry point](../../src/liteworld/cc/study.py) separately
   checks the full key, controller, family and level order against the
   frozen schedule. The authorization record binds validation returns,
   levels, action names and global IDs. A successful collector exit
   cannot permit a fit. A failed gate returns before collecting training
   rows. No duplicate midpoint case arose on calibration.
   All later tables use ordered *local* columns. The first and second
   probe map them through the bank immediately before simulation.
   [Tests](../../tests/test_cc_study.py) cover a permutation, an induced
   lateral command history, both gaits and reverse replay order.
2. **Schedule.** [FITS.md](FITS.md) locks pilots, heuristic, margin row
   assignment, ID ablations, aggregation and transfer. The two static
   targets use an independent ID mask. The pilot winner may coincide
   with a control, in which case the fit is reused. The same bank and
   pilot are shared across both policies. Source-only refits consequently
   test transfer conditional on a joint development procedure.
3. **State and budget.** On the acquisition keys both arms pay for one
   history prefix at 85, rebuilding through 105, then one 80-tick
   continuation per action. Costs per arm include the common pilot and
   margin data. Shared computations appear once in the registry. Exact
   ordering of first actions and proposal checkpoint hashes precedes
   second-table collection. For fixed volume we retain absorbing rows
   in fitting, where an additional override only incurs cost. The fall
   mask is external to the learner and uses simulator termination.
   No override after failure is allowed at evaluation. Evaluation tests
   equality of every realized first-action return and the corresponding
   second-state no-op branch, including the recorded metrics.
4. **Metric interpretation.** Hardware safety is outside
   scope. Secondary tracing covers the first eight calibration or
   preflight keys in each family and gait. It measures actual motor
   torque from each substep, horizontal error relative to fixed world
   +x, net displacement after onset, final absolute heading, contact
   friction and contact-free ticks. [Raw traces](../../results/cc/physical_trace.csv)
   compare torque to XML default class ranges that were inactive.
   They are diagnostics, not verified hardware ratings. This subset
   does not change severity selection. Work after a fall follows the
   [amendment](AMENDMENTS.md).
5. **Claims.** Apply one primary pooled comparison. The sham error
   statistic averages seeds and gaits inside key before resampling.
   At 160 sham keys one harm anywhere fails the exact upper-bound
   criterion. Report per-gait results, conditional variation across fits
   and secondary estimates as descriptive. A passing oracle measures
   opportunity under known futures only. Dynamic scheduling, hardware
   robustness and containment of rare harm remain untested.
