# Decisions for the 4 GiB Go2 run

## What transfers

[OmniReset](https://omnireset.github.io/) motivates spreading reset probability over useful states. [AlphaNIST](https://alpha-nist.github.io/) uses success to direct practice. We construct five banks from real simulated control boundaries, preserve frozen memory and resample future faults. No historical action enters the PPO buffer. Our [SGS](https://arxiv.org/abs/2610.12465) variant uses the shape of a symmetric Beta(1.5,1.5) density, plus a floor and uniform mixture. It tracks future disturbance families, not individual poses. The kernel parameters here are a local design choice.

[Thangeda’s post](https://x.com/pthangeda_/status/2136898112086016357) reports a Wuji hand on YAM, Newton and two hours on a 5090. His [reply](https://x.com/pthangeda_/status/2137233056511447095) mentions AlphaNIST assets and a possible visual/collision mismatch. No hardware scaling factor, progressive solver schedule or contact simplification is inferred from the clip. The practical test here is closed-loop throughput plus full-episode native replay.

[Residual RL](https://arxiv.org/abs/1812.03201) suggests retaining the deployed controller. [PPO](https://arxiv.org/abs/1707.06347) and the [RSL-RL implementation](https://github.com/leggedrobotics/rsl_rl/blob/main/rsl_rl/algorithms/ppo.py) inform the likelihood ratio and clipped surrogate. A small local implementation keeps the existing Torch environment and makes the terminal-state bootstrap and action transformation explicit. [Massively parallel walking](https://arxiv.org/abs/2109.11978), [Legged Gym](https://github.com/leggedrobotics/legged_gym) and [Walk These Ways](https://github.com/Improbable-AI/walk-these-ways) motivate batched trajectories and command coverage.

[MuJoCo Warp](https://mujoco.readthedocs.io/en/latest/mjwarp/), [mjlab](https://github.com/mujocolab/mjlab), [Isaac Lab](https://github.com/isaac-sim/IsaacLab) and [Playground](https://github.com/google-deepmind/mujoco_playground) provide alternatives for GPU simulation and task organization. The [prior local probe](../research/BACKENDS.md) already established a compatible Warp stack. Direct bindings keep identical assets and avoid a second task framework. We retain all collision shapes. No speed claim for Newton, MJX or reduced physics.

## Further tests

[Blind Precise Assembly](https://arxiv.org/abs/2610.23849), [RMA](https://arxiv.org/abs/2107.04034), [DreamWaQ](https://arxiv.org/abs/2301.10602) and [HIM](https://arxiv.org/abs/2312.11460) motivate studying recent response history. First measure whether the residual fails specifically when a fault clears. A short causal encoder can then be compared with the MLP at equal sample budgets. [Fault-tolerant locomotion](https://arxiv.org/abs/2210.00474) studies joint locking. This run simulates temporary PD authority loss, which does not establish tolerance to a locked joint.

## Process isolation

[Orca accounts](https://orca.dev/docs/agents/codex-hot-swap), [per-tab servers](https://orca.dev/docs/agents/codex), [dispatch and completion](https://orca.dev/docs/cli/orchestration), [hibernation](https://orca.dev/docs/agents/hibernation), [hooks](https://orca.dev/docs/agents/hooks-memory) and [usage](https://orca.dev/docs/agents/usage-tracking) were reviewed. The local queue uses no agent login, provider settings, terminal handles or callbacks. Incidents are recorded locally.
