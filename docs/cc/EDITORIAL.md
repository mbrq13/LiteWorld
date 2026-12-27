# Editorial and figure notes

## Reading the reference report

The 24-page [ECSE 552 report](https://brikmeza.web.app/assets/reports/ecse-552-action-free-videos.pdf) uses a single text column, serif type, a centered title between rules, a narrower abstract, numbered sections and bold run-in labels. On p. 3 a compact requirements table gives the target and observed status together. On p. 6 the numbered objective sits between the definitions of its inputs and the implementation choices. The matched filmstrip on p. 10 names the start, rows and times directly in its caption. Numerical citations keep the experiment narrative short. The contribution statement and numbered references on p. 15 separate ownership from evidence. The appendix moves diagnostics such as the checkpoint plot on p. 23 outside the main argument.

LiteWorld uses two columns for the narrower equations, numerical comparisons and short subsections. The abstract, branching diagram, paired rollouts and main effects span both columns. The report places evidence for the failed criterion beside the positive pooled estimate. The repository holds the full protocol, incident history, manifests and repeated diagnostics. No course, university or venue affiliation carries over from an example.

## Robotics references and decisions

| Reading | Editorial decision |
|---|---|
| [RoboGauge project](https://robogauge.github.io/complete/), [RSS paper](https://roboticsproceedings.org/rss22/p156.html) and [Go2 RL Lab](https://github.com/wty-yy/go2_rl_lab) | Identify the exact actor, protocol and simulator next to the results. Keep the upstream Stress grid separate from fixed-time interventions. |
| [MuJoCo MPC](https://github.com/google-deepmind/mujoco_mpc) and [predictive sampling paper](https://arxiv.org/abs/2212.00541) | Show the simulator early. Separate a live executable example from the installation details and the offline replay. |
| [legged_gym](https://github.com/leggedrobotics/legged_gym) and [CoRL paper](https://proceedings.mlr.press/v164/rudin22a.html) | Distinguish training and execution. Identify the terrain, parallelism, compute budget and limits of the simulation. |
| [PA-LOCO project](https://qrz-lab.github.io/PA-LOCO/), [code](https://github.com/QRZ-Lab/PA-LOCO) and [IROS paper, Fig. 3](https://arxiv.org/pdf/2407.04224) | Connect the disturbance and time-stamped images to a measured physical trace. Define the release time and preserve both positive and negative cases. |
| [RMA, RSS 2021](https://ashish-kmr.github.io/rma-legged-robots/) and [Walk These Ways, CoRL 2022](https://gmargo11.github.io/walk-these-ways/) | Group demonstrations by condition and identify what changed between runs, including the underlying command. |
| [Residual RL, ICRA 2019](https://residualrl.github.io/) and [Recovery RL, RA-L 2021](https://sites.google.com/berkeley.edu/recovery-rl/) | Explain the base controller, authority of the correction and failure signal before interpreting a recovery. |

## Visual encoding

The [IEEE preparation guide](https://proceedingsoftheieee.ieee.org/resources/guidelines-for-figures-and-tables/), [Okabe and Ito](https://jfly.uni-koeln.de/color/) and [Rougier, Droettboom and Bourne](https://journals.plos.org/ploscompbiol/article?id=10.1371%2Fjournal.pcbi.1003833) informed the choices below.

- The comparison uses dashed slate for frozen control and solid blue for LiteWorld. Orange marks the intervention. The effect plot instead distinguishes controllers, explicitly labeled by circles and squares. Black diamonds give the pooled contrast.
- A white background, common text size, thin reference lines, visible zero and capped intervals keep both direction and uncertainty readable. The effects panels have independent labeled horizontal scales so the large actuator contrast does not compress the pooled findings.
- Plots and diagrams retain vector text. Embedded raster panels are unretouched MuJoCo views with matching camera geometry and aspect-preserving crops. No external illustration, generative image model or synthetic data series enters a figure.
- [Figure sources and commands](../../paper/README.md) bind each panel to its inputs. The [film guide](DEMO.md) identifies the verification key and timing for each clip. Examples were selected by outcome after evaluation, so the quantitative estimates use the entire scheduled sample.

## Supplementary video

The [PA-LOCO film](https://qrz-lab.github.io/PA-LOCO/) separates its title
from the experiments. [RoboGauge](https://robogauge.github.io/complete/)
uses adjacent views to compare the same task. The short [RMA comparisons](https://ashish-kmr.github.io/rma-legged-robots/)
leave the feet and terrain unobstructed. In LiteWorld the controller
names stay above the motion and a two-line caption below it explains
the command, correction and measured outcome in sequence. The closing
table separates the full test from the four examples. All footage
comes from the [live simulation](../../src/liteworld/cc/demo.py).
