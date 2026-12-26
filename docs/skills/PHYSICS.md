# Audit of the original incidents

## From branch labels to physical episodes

The legacy 10 Hz check stops at a downward clearance below 0.145 m or a trunk vertical component below 0.55. Contact with a barrier at any 2 ms step counts as a collision. Clearance is the downward distance to the support geometry, excluding barriers. It is neither absolute world height nor distance to the true support polygon. A terrain edge can change it abruptly. The previous goal metric requires a crossing of 4.1 m within ±0.75 m of the lane center by 6 s, no collision and no historical fall. Its tracking error treats all velocities after termination as zero. No historical result was changed.

The [123 nominal incident windows](../../results/skills/audit.csv) come from 34 earlier source episodes. They overlap. We replayed the logged exploration prefix, then the same nominal command through tick 60 or 15 ticks beyond the event, whichever came later. Prefix contact and branch event identities are checked against the archive. Each record retains a full [compressed replay schema](REPRODUCE.md). The table below describes the incident tick. The last two columns use the next 1.5 s.

| Window type | n | Mean clearance m | Roll/pitch rate norm rad/s | Foot support fraction | Slip m/s | Saturation | Trunk contact | Above legacy threshold at end | Sustained window found |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Previous barrier contact | 67 | .291 | .531 | .990 | .416 | .006 | 35 | 67 | 18 |
| First clearance failure | 33 | .119 | 1.453 | .990 | .951 | .117 | 5 | 26 | 5 |
| First barrier contact | 23 | .305 | .594 | .923 | .376 | .001 | 12 | 23 | 4 |

Sixty-five of 67 previously colliding windows were new or ongoing barrier contacts, and two crossed the low-height threshold. The preceding prefix contained 10.45 contact ticks on average. Restoring locomotion later cannot restore strict success. In the first-clearance group, 21/33 had non-foot limb contact at the event, 20/33 had at least one joint outside a model position range at the sampled tick and all had a limb contact somewhere in the complete trace. MuJoCo models joint limits as compliant constraints. No first clearance event crossed the tilt threshold. An apparently well-supported robot can be sliding rapidly on its feet.

## Operational definitions

Terrain geoms have world body ID zero. The designated box is the barrier. The four 22 mm distal spheres identify feet in the pinned XML, validated at model creation. Any base geom touching the world is a trunk violation. Any non-foot link touching terrain or a barrier counts as a limb contact. Self-contact is excluded. Ground foot support is the fraction of 50 substeps with at least one foot-ground contact. It is an occupancy measure. Contact with a barrier can coincide with a trunk or limb violation.

For detailed audit and branch supervision we sample every fifth substep with contacts. Contact-point velocity uses the body point Jacobian times generalized velocity, projected onto the two tangent axes. Slip averages speeds for foot-ground contacts with normal force above 1 N. The result is an approximate solver-step diagnostic. Peak normal force is a sampled impact proxy. Saturation is the fraction of joint/substep actuator torques reaching 99% of the derated bound. The [instrumentation](../../src/liteworld/skills/physical.py) keeps these diagnostic labels out of inference.

A supported return requires five consecutive observations with height ≥0.225 m, trunk vertical component ≥0.90, roll/pitch rate norm ≤3 rad/s and foot occupancy ≥0.30. No barrier, limb or trunk contact is allowed in those ticks. Forward advance from first to last sample must reach 0.10 m. The posture limits inherit the older instability flag. Five samples reject isolated height rebounds. Occupancy allows short aerial phases and the displacement floor rejects stationary crouching. These are operational choices, without a certification claim. Five consecutive legacy violations define persistent failure separately. An earlier stable interval does not imply the episode finishes stable.

The old one-second continuation yielded 30/33 above threshold and seven stable endings under its older rule. With the new definitions, 5/33 contained a sustained window within 1.5 s and only 1/33 ended with such a window. These measures use different time horizons and conditions. Early termination removes real returns to motion, but simply relabeling every height rebound as recovery would overstate them.

## Inspected examples

The [replay video](../../results/skills/history.mp4) compares two nominal start times on each of two source episodes. At 2.5 s in 730021 both traces show a low, broadly splayed posture despite frequent foot contact. At 3.6 s the two branches display different non-foot contacts. In 730001 at 4.2 s the trunk presses against the barrier with a positive clearance and little additional progress. This is a separate failure mode from a loss of support. The images use recorded generalized positions at 10 Hz. All actors are simulated.
