# Research log | 26 December 2026 UTC

- 13:28. Verified local HEAD 8310077, 29 GiB free storage and an available GTX 1650. Inspected the pinned XML, historical event code, earlier triggers and the benchmark adapter.
- 13:30. Completed 123 historical instrumented continuations from 34 sources. Five first-clearance windows contained a half second of clean supported progress within 1.5 s. The high observed support fraction at the incident coincided with rapid slip. Separated strict evaluation from continued motion.
- 13:31. Fixed the initial gate and compared two simulated lookaheads, two joint directions, constant controls and analytical feedback. Only two saves at one second for the command bank. No unique joint saves. A receding 0.8 s forecast avoided eight of nine support violations without satisfying the full endpoint in that family.
- 13:32. Inspected replays of 730021 and 730001. The extended command duration left little opportunity for the gait to settle. Proposed a second independent gate using short feedback maneuvers followed by release. No threshold change.
- 13:33. The second library reached 5/24 at one second on fresh development cases, passing the gate. Removed the joint path. Selected seven pulse options and hold, with a short-horizon feedback teacher. The two gates have different scenes and cannot establish a causal gain for release.
- 13:34–13:37. Froze the protocol, generated pilot sources and calibrated a classifier against a value scorer. Mean greedy validation utilities were −0.02859 for cloning and −0.05282 for value, against −0.10893 random and +0.05182 hold. The scale condition allowed beating either baseline. Scaled only cloning, retained hold in comparison. The first pilot invocation had a missing import corrected before fitting.
- 13:38. The frozen CTS generated invalid actions after a historical fall. Reproduced on mixed seed 1050000 V3 at tick 47 after termination at tick 23. Added explicit censoring, checked that a strict fall precedes the warning, and repeated the full baseline suite. Earlier trial files are excluded.
- 13:42. Seven new unit and integration tests passed. The first external run failed before recording tasks when native modules were imported inside worker processes. Loaded the pinned upstream registry before forking and retried. The full cost of data discovery is charged to all curricula.
- 13:47. All 160 training sources available. Of 960 starts 347 had an unsafe hold and 25 had a sustained alternative. Nine full fits used the same 400 updates each. The validation threshold 0.15 reached +0.0361, below hold. Locked parameters before starting the learned closed-loop matrix.
- 13:50. Completed 240 sources and the repeated 480 baseline trials. Zero differences in scenario hashes, goal, fall, collision, tracking or effective progress between the first and censored passes. Test sources contain seven true opportunities among 288 states. The viable policy missed every rescue even with the predictive threshold removed.
- 13:52. The first fixed video pair was reproduced and its strict outcomes checked. Completed 144 CTS100 trials. Launched a post-selection continuation audit on the 48 held-out teacher sources. Compare all options under the original training approximation with full Guard replanning. Keep all labels out of fitting.
- 13:53. All four legacy verifiers passed. Test suite passed 46 tests. Independent GPU optimization from shared sources reproduced 21 selected networks and calibration constants exactly.
- 13:55. The original evaluation process was terminated by signal after 627 learned trial records. Resumed from atomic per-job records to complete 960 learned or switch trials without resampling.
- 13:57. Completed 36 RoboGauge Single runs. CTS intervention failed on obstacle seed 2 due to roll. The initial adapter raised after the official pipeline recorded a zero. Updated only the wrapper to retain such scored physical failures. The exact rerun matched the upstream YAML byte for byte. Counted it once.
- 13:58. Primary success was 32.08% for viable, 32.50% Guard and 37.50% V2-R. The study failed its primary criterion. Added a separate crossed impulse diagnostic because 137/158 student falls occurred before impact. Froze IMPULSE.md and used independent seeds with no changes to fitting or main scores.
- 14:00. Completed replay of 48 independent sources with full Guard. One of seven previously useful opportunities was still useful. Each viable fit saved 2/3 opportunities under Guard and also introduced 12–16 harmful decisions.
- 14:02. All 360 supplemental impulse trials succeeded. This comparison suffers from a ceiling effect. Closed the experiment without tuning additional scenarios. All 48 tests passed. Reconstructed paired estimates and official score fields and inspected the output figures and videos.

## Local accounting

The experimental window was approximately 34 minutes from the host audit through the final supplemental run. Four simulator workers per primary job, three for matched Guard continuation, two for RoboGauge. Processes overlapped. Use the individual measurements below for scale. They cannot be added to recover elapsed time. The 24 h cap is a maximum.

| Stage | Wall s | CPU s where measured | Note |
|---|---:|---:|---|
| Full bank pass | 751.63 | — | reused 64 pilot sources |
| Full nine CUDA fits | 64.36 | — | sum of fit records |
| Repeat pilot + remaining fits | 283.31 | 67.75 | separate process, identical weights |
| Repeated baseline pass | 364.50 | — | 480 trials |
| Learned matrix | ~625 | — | final progress at 438.86 s before interruption, resumed invocation 185.64 s |
| Transfer | 109.99 | 303.95 | 144 trials |
| Continuation diagnostic | 466.11 | 1,190.84 | 2,304 branches plus prefixes |
| Crossed impulses | 148.97 | 562.21 | 360 trials |

The repeat train process reached 1,007 MiB maximum resident set. Simulation timings use the highest single-process resident set where reported, not aggregate memory. Compressed acquisition and audit data plus historical test sources occupy roughly 11 MiB in the data archive. [Simulator warnings](../../results/skills/simulator_warnings.txt) include repeats and diagnostic replay. Count censored trials with the invalid column. Older commits and prior artifacts remain separate. The next scientifically useful comparison requires planner-matched training labels and independent validation against hold.

- 14:04. During final reconciliation we identified a coverage error in the frozen protocol text. The 19-choice development search obtained five saves at one second. The retained eight-choice bank covered four. Case 1011031 required a four-tick right correction absent from the bank. Four still passes the gate. Preserved the original document hash and all fits.
