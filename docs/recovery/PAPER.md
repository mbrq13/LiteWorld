# Recoverability-Aware Active Counterfactual Learning for Quadrupedal Locomotion

*LiteWorld · simulation study · working draft, December 2026*

## Abstract

Can an action-conditioned risk predictor help a frozen gait by prioritizing decisions where the outcome can still change? We replayed 123 historical incident windows in MuJoCo. Prior contact had already invalidated route success in 67. Among the remaining 56, a finite search found a sustained local save in one window at 100 ms lead and 40 at one second. A separate development gate supported further experiments with velocity commands. We compared uniform, event-focused and model-guided acquisition of CEM proposals under identical incremental simulation and optimization budgets. Active acquisition collected 164 discordant states in 960 queries versus 62 uniform and 138 event-focused. Pair ordering on independent proposals remained near chance. Active control reached 51/180 goals (28.3%), versus 36.7% for Guard and 38.3% for V2-R on the same scenes. A separate leg extension intervention did not improve goal count. These findings distinguish the ability to acquire contrasting outcomes from the ability to exploit them in feedback control.

## 1. Introduction

[LiteWorld V1 and V2](../../README_V3.md) left an attribution problem. A better forecaster can still choose poorly when the frozen gait cannot respond quickly enough, or when most alternative actions lead to equivalent consequences. In the [V3 study](../cf/PAPER.md), equal training window counts favored counterfactual over conventional action ordering (64.3% versus 57.1%). At matched physics cost this reversed (49.0% versus 59.1%). Closed-loop success changed by −0.83 percentage points, 95% interval [−2.50, +0.83], with 43 falls per 360 attempts in both arms. Replacing the planner gave an uncertain +1.67 points [−3.33, +6.67]. We therefore hold architecture and loss fixed. We ask when intervention can work, whether a fixed committee can locate such decisions before querying the simulator, and whether that allocation improves control.

## 2. Related work

The [prior implementation review](../cf/RESEARCH.md) covers counterfactual evaluation of frozen gaits, learned forward dynamics and recovery policies. Reachable improvement and allocation are central in [Li](https://arxiv.org/abs/2607.21867). [Perceptive forward dynamics](https://arxiv.org/abs/2504.19322) motivates evaluating candidate motion and failure together. [Predictive Safety Curricula](https://arxiv.org/abs/2609.37070) motivates testing an event-enriched acquisition baseline. [PETS](https://arxiv.org/abs/1805.12114) motivates disagreement as a sampling signal. We test a specific data allocation rule with shared histories and physical budgets. We make no claim of architectural novelty.

## 3. Method

### 3.1 Recovery and outcome definitions

For every historical nominal incident we replayed all six stored branches, matching the original arrays exactly. We reconstructed each prefix from the exploration commands and switched to nominal at the original anchor. For a lead of L ticks we restored the integration state and frozen CTS memory L ticks before the first nominal event's **tick end**. Labels have 100 ms resolution. When L exceeds the original warning time the intervention replaces part of the exploration prefix. No method can undo a previous route contact.

A sustained local save requires no barrier contact or fall through five ticks beyond the incident and net forward motion of at least half the commanded distance over the entire interval. We separately count prevention through the original deadline. We test six original constant commands, two mirrored lateral pulses with a return correction, and two generations of four simulated two-knot CEM plans with two elites. The privileged optimizer orders plans by sustained save, clearance of events, survival duration and displacement. It is separate from the learned Guard planner. The strategies have different candidate counts. The search measures sampled feasibility without proving optimality.

A separate [development gate](../../results/recovery/gate.json) used 48 previously unused mixed and support scenes with a straight nominal roll-in. Of 46 incident scenes, 31 admitted a one-second save, including 15/27 falls and 16/19 contacts. This passed the [20% criterion](PROTOCOL.md). The high-level experiment proceeded without a low-level residual. The V3 test windows contributed no model selection, fitting or gate decisions.

### 3.2 Acquisition from planner proposals

Roll in with Guard until first failure or six seconds, logging the elite mean and 48 proposals in its final CEM generation at each decision. Truncate plans to six ticks to preserve the prior M1 interface. Each strategy chooses five states per episode without replacement and four actions per state. The first is always Guard's selected plan held open loop. Uniform samples times uniformly and three random alternatives. Focus increases time weight from 0.05 to 1.05 if instability or an incident occurs in the next six ticks of the logged prefix.

Active uses the three frozen V3 direct estimators. For each proposal, r is mean predicted fall probability plus 0.7 times mean contact probability, d is across-fit standard deviation of that weighted score and v is 0.2 times predicted displacement clipped to [0,1] minus r. Time weights are proportional to 0.01 + range(r) + max(d) + max(v) − v(Guard). Risk range proxies outcome sensitivity. Uncertainty targets poorly resolved predictions. The utility gap favors decisions with plausible improvement. After Guard we take the highest v, highest r and highest d among remaining proposals. This is a single batch of model-guided acquisition. No outcomes from unqueried branches enter the rule.

### 3.3 Learning and comparison

The [same direct model](../../src/liteworld/cf/model.py) consumes ten proprioceptive/action frames, three pooled depth views and masked candidate prefixes. We retain its historical training normalization, masked hazard likelihood, 0.12 motion loss and 0.025 sibling ranking loss. We adapt each matching fit for 12 epochs with AdamW at 0.0003, batch size 48 states. Checkpoint selection uses validation hazard and motion loss, followed by logistic calibration on the same validation cases. Every fit consumes 60 or 240 updates at 48 or 192 sources. The common V3 weights are a prior. Costs reported here are incremental.

A 10 Hz risk supervisor scores six ticks of Guard's eight-tick CEM proposals and applies only the first command. The frozen 50 Hz CTS gait runs at 500 Hz physics. The [V3 rescorer](../../src/liteworld/cf/inside.py) uses risk weight 1. The archived Guard and V2-R baselines retain their original models, with V2-R weight 0.45. Bounds and correction radii are common. The stronger baselines are system comparisons. Only the three adapted arms isolate acquisition differences.

## 4. Experimental setup

Seeds start at 910000 for development, 920000 for training, 930000 for validation, 940000 for prediction and 950000 for control. We used 192 training, 48 calibration and 80 predictive test trajectories. Each arm pays for settling, the shared prefix, and exactly 120 branch ticks per training episode. After a terminal fall the remaining steps execute with masked labels. The [data specification](REPRODUCE.md) records shapes and costs. A nested 48-episode study tests data efficiency. The three training seeds (131, 317, 719) share one acquisition draw.

Each of 20 fresh control seeds spans mixed terrain with a barrier, support loss and traction loss. The dynamics change at 1.3 s, followed by an 8% stronger push at 3.8 s. Goal success requires crossing x = 4.1 m in a ±0.75 m lane by six seconds and remaining incident-free. A contact or fall zeroes progress. Velocity error uses the original reference with zero realized velocity after termination. Unsuccessful trials receive six seconds. Compare 840 trials and 360 additional [route diagnostics](DIAGNOSTICS.md). The prespecified win requires positive lower success bounds against Guard and V2-R, no greater fall rate, at least 95% of their progress and positive paired gains over both acquisition controls.

Intervals use 10,000 paired bootstrap draws, clustered on source episodes for prediction and on scene seed after averaging fits and families for control. They condition on the fitted models. Secondary intervals are exploratory without multiplicity correction.

## 5. Results

### 5.1 Why only 21 saves in 123 windows?

The 123 windows came from 34 sources. The [incident table](../../results/recovery/incidents.csv) partitions the original outcome. The 21 historical saves measure six-tick event avoidance from the original anchor without a progress requirement.

| Status at anchor | Windows | Event in first tick | Original bank saves |
|---|---:|---:|---:|
| Earlier route contact | 67 | 59 | 3 |
| First incident, clearance failure | 33 | 5 | 11 |
| First incident, barrier | 23 | 7 | 7 |

None of the 71 first-tick events was avoided by the original commands. Only 18 of 21 local saves could still matter to an eligible route. The 56 clean windows represent 27 sources. Different anchors can share an incident time.

All 33 first falls across 13 sources crossed the 0.145 m clearance threshold without crossing the tilt threshold. [One-factor replays](../../results/recovery/attribution.csv) held the full command history fixed. Restoring either nominal friction or motor gain prevented all 33 incidents through the original window. Removing payload and restoring inertia prevented 27. Removing the push prevented zero. These interventions change the entire trajectory, and their effects overlap. They do not yield additive causal shares.

A [post-terminal check](../../results/recovery/continuation.csv) continued the nominal command for one second. No trunk crossed the tilt threshold during that second. Thirty finished above the clearance threshold, seven ended with three stable ticks and no barrier contact. The reported fall metric therefore includes transient losses of support. All official termination criteria remain unchanged.

| Lead | Eligible | Constant | Pulse | CEM | Any sustained save |
|---|---:|---:|---:|---:|---:|
| 0.1 s | 56 | 1 | 0 | 1 | 1 |
| 0.5 s | 56 | 19 | 17 | 18 | 27 |
| 0.6 s | 56 | 25 | 15 | 16 | 32 |
| 1.0 s | 56 | 33 | 26 | 34 | 40 |
| 1.5 s | 54 | 40 | 29 | 38 | 43 |
| 2.0 s | 32 | 23 | 21 | 21 | 26 |

At one second the constant bank delayed all 56 events through the original deadline but only 33 met the sustained criterion. The union saved all 23 barrier cases and 17/33 clearance cases. The [full search](../../results/recovery/search.csv) covered 1,033 window-lead combinations. Optimizing lead and plan with hindsight saved 51/56 at least once. This differs from a deployable success rate. The figure shows the union's source-cluster interval and a sensitivity analysis restricted to the same 19 independent sources throughout.

![Local recovery by intervention lead](../../results/recovery/lead.png)

### 5.2 Query yield and held-out prediction

| Acquisition | Steps per arm | Discordant states | Guard plan failed with alternative | Pair accuracy | Fall Brier | Fall AP | Fall ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Uniform, 48 | 405,800 | 18 | 9 | .485 | .083 | .529 | .028 |
| Focus, 48 | 405,800 | 26 | 10 | .480 | .084 | .502 | .029 |
| Active, 48 | 405,800 | 30 | 12 | .488 | .083 | .528 | .030 |
| Uniform, 192 | 1,573,050 | 62 | 32 | .498 | .080 | .531 | .025 |
| Focus, 192 | 1,573,050 | 138 | 69 | .475 | .079 | .562 | .023 |
| Active, 192 | 1,573,050 | 164 | 65 | .483 | .077 | .594 | .025 |

The full active strategy gained 0.531 discordant states per episode over uniform [0.380, 0.693], versus 0.135 over focus [−0.010, 0.286]. Active collected fewer actionable Guard failures than focus. Its 99 other discordant states contained a successful Guard plan and at least one unsafe alternative.

The independent test contained 400 states with 1,600 branches, 208 fall labels and 14 contact labels. Only 42 states produced the 136 discordant pairs, including 18 opportunities to improve on the selected open-loop plan. Active minus uniform [concordance](../../results/recovery/ordering.csv) was −1.47 points [−7.44, +3.89]. Selecting minimum predicted risk avoided 10 of the 18 failures on average but introduced 12.3 new ones per fit. Active improved fall Brier over frozen M1 by −0.0118 [−0.0207, −0.0037]. Its difference against uniform was −0.0028 [−0.0079, +0.0022]. Contact AP was .055 for active and .189 for uniform. [Per-fit scores](../../results/recovery/predict.csv) and [paired contrasts](../../results/recovery/contrasts.csv) include the negative results. Error bars below are across-fit SD.

![Acquisition yield and action ordering](../../results/recovery/yield.png)

### 5.3 Does the acquisition advantage survive control?

| System | Goals | Falls | Contacts | Effective m | Tracking | Mean lead s | Alerts ≥300 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Guard | 22/60 | 35 | 1 | 1.639 | .574 | .320 | 23/35 |
| V2-R | 23/60 | 34 | 3 | 1.708 | .553 | .362 | 24/34 |
| Frozen V3 M1 overlay | 58/180 | 114 | 8 | 1.435 | .584 | .412 | 99/114 |
| Uniform | 53/180 | 117 | 2 | 1.409 | .575 | .369 | 87/117 |
| Focus | 52/180 | 112 | 5 | 1.460 | .585 | .353 | 83/112 |
| Active | 51/180 | 116 | 6 | 1.401 | .584 | .413 | 93/116 |

Each adapted condition has three fitted policies on the same 60 scenes. Active success had 7.64 percentage points of between-fit SD. Active minus Guard success was −8.33 points [−21.11, +3.33]. Against V2-R the difference was −10.00 [−21.67, +1.11]. Active achieved 82% of V2-R effective progress. Relative to uniform it changed success by −1.11 points [−8.89, +6.67] and relative to focus by −0.56 [−7.22, +5.56]. Observed success, progress and fall estimates fail the joint criterion. The intervals do not establish equivalence.

Tracking is the root mean weighted squared velocity error, with angular weight 0.4 and linear weights 1. Lead uses the earliest predicted fall probability ≥0.20 in the last six decisions before the incident tick ends, counting misses as zero. Guard logs predictions without using them for its cost. Guard and V2-R predict over eight ticks, M1 over six. Warning counts condition on the controller's own fall episodes and are descriptive. The [per-family summary](../../results/recovery/summary.csv) and [paired comparisons](../../results/recovery/paired.csv) include command changes, work rate and latency.

![Success, fall and progress contrasts](../../results/recovery/control.png)

### 5.4 Sampled performance limit

An oracle allowed to select the best completed trajectory from two baselines, twelve individual overlay fits and six additional feedback variants reached **37/60** goals. The [route envelope](../../results/recovery/envelope.csv) was 14/20 mixed, 3/20 support and 20/20 traction. Choosing only between Guard and V2-R after seeing the outcomes would yield 30/60. On 16 support courses and one mixed course every sampled trajectory fell. Thus feedback policy selection with hindsight leaves substantial room for improvement on some courses and very little demonstrated room on support. The 37 successes are a lower bound on feasibility with a privileged chooser in this command space and the exact ceiling for this finite library. The data cannot identify a global optimum.

### 5.5 Separate low-level test

The concentration of support failures motivated an [exploratory intervention](RESIDUAL.md). A feedback bias straightens each leg at 50 Hz below 0.26 m clearance, using the last high-level observation and retaining torque saturation. The gait weights, raw previous actions and Guard commands remain governed by the same policies. The bias changes joint authority. This comparison has a separate reference arm and seed block.

Among two positive biases validation selected 0.15 rad over 0.30 rad. Zero bias had slightly better utility than either. On 60 new paired scenes both the zero and positive arms reached 17 goals. Falls went from 41 to 38, a difference of −5.0 points [−16.7, +6.7]. Contacts increased from two to six, +6.7 points [+1.7, +13.3]. Progress changed by +0.110 m [−0.300, +0.555] and absolute mechanical work by +35.9 J [−50.3, +117.8]. On support both arms fell 19/20 times. These [secondary results](../../results/recovery/residual_paired.csv) do not support adoption of this residual.

### 5.6 External evidence

The [RoboGauge breakdown](ROBOGAUGE.md) reports all eleven official output fields by policy, method and terrain. These are the archived V3 runs. CTS reached 5/6 goals in every terrain before and after filtering. MoE lost one stair goal and retained the same counts on wave and obstacles. The sample does not validate active acquisition externally.

## 6. Discussion

The most reproducible gain here concerns **finding informative action contrasts** versus random acquisition. A decision with at least one bad option may already have a safe Guard plan. Seeking high risk range can therefore teach avoidance of bad overrides without revealing a useful rescue. The count of rescuable plans was similar to event-focused sampling. A forecaster can improve average fall probability estimates while ranking nearby alternatives poorly. An open-loop branch also differs from a feedback trajectory that replans after one tick.

Local opportunity rose with lead in aggregate. The original six-step forecast cannot see one second ahead. At one second the sampled strategies avoided 23/23 contacts and 17/33 support losses, with large differences between local and full-route performance. A future validation study could test an earlier decision trigger by querying longer feedback continuations at the same physics budget. It would need fresh scenes and an explicit definition of persistent loss of support. The current results justify neither changing the test labels retrospectively nor calling every threshold crossing irreversible.

## 7. Limitations and reproducibility

This is simulated Go2 locomotion with ideal velocity and clearance estimates. The actuator intervention is a limited diagnostic. The search banks are finite, windows overlap within sources, and varying the lead changes the initial state and exposure duration. Training arms share historical models, so the estimate concerns adaptation from a particular prior. One acquisition draw and three fits leave uncertainty about training variation. Rare contacts and discordant states limit precision. Validation is reused for checkpoint selection and calibration. Per-episode p95 latencies include sensor acquisition and reflect concurrent jobs. They do not certify hard real-time operation.

The [local reproduction guide](REPRODUCE.md) records inputs and stage commands. The four-worker oracle and acquisition jobs took approximately 511 and 378 seconds through their last logged source. The first 18 CUDA fits took 60.6 seconds including loading, with peak PyTorch allocation 86.8 MiB. The [500 ms trace](../../results/recovery/gpu.csv) averaged 10.4% device utilization and peaked at 267 MiB total usage on the GTX 1650. Primary control jobs took 134.5 and 222.3 seconds and overlapped. The simulation work dominated. [Protocol hashes](../../results/recovery/protocol.sha256) enable integrity checks, without providing independent time registration.
