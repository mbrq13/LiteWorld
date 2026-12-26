# Sampling and execution lock

This supplements the [prospective protocol](PROTOCOL.md) before any draws.
All counts below are independent scenario keys **per family**, shared across
controllers. Each key fixes the same random draws across levels and actions.
Use key = 1,000,000 × split index + 10,000 × family index + replicate,
zero-based replicate and family order impulse, force, friction, payload,
actuator, support, sham. ID commands are uniform from 0.45 to 0.85 m/s,
OOD from 0.90 to 1.00 m/s. No other parameter changes for OOD.

| Index | Split | Count |
|---:|---|---:|
|1|preflight sham|32|
|2|severity calibration|16|
|3|independent validation|48|
|4|training|160|
|5|pilot selection|32|
|6|margin|96|
|7|ID|96|
|8|OOD|48|
|9|sham test|160|

Use the five physical levels per family from PHYSICS.md. If no early-eligible
level reaches 20–80%, insert the midpoint between adjacent eligible levels
bracketing 50%, else multiply the closest eligible extreme by 1.5 (ceiling)
or 0.5 (floor), capping fractional losses at 1. If an early-ineligible upper
neighbor exists, use its midpoint with the eligible ceiling instead. Skip
expansion if all levels are early-ineligible. Repeat only on calibration keys.
Lock results before validation. Use the mean of both policies at each level.
Preflight and curve screens use only the frozen controller. Validation
evaluates all actions once at the first probe. Include early failures as
forced abstentions in unconditional differences, with conditional recovery
reported separately. The diagnostic oracle has realized future information.
Treat confidence bounds for its four families as screening tools only.
The utility error term is measured over the final 25 ticks with maximum
penalty after failure. Energy and tilt cover the full trajectory.

Use two CPU rollout workers while official evaluation runs, up to four
afterwards. Time and count executed steps including prefixes. Save atomic
replay shards and record each phase in the central registry. Early gates
have a four-hour cumulative deadline. Use fresh output roots on reproduction.
No test decisions until the bank, predictors and calibration rules are frozen.
