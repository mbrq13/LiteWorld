# Protocol history

## Post-failure integration, 26 December 2026, 14:38 UTC

The screening job stopped after the impulse blocks, before inspecting
validation contrasts and before any fitting. No test keys had been used.
MuJoCo raised acceleration and control warnings. An audit of work above
5,000 J identified 11/1,248 branches in those blocks. On independent
stepwise replay every affected branch crossed the absorbing fall threshold
before excessive work and then a simulator reset. See [tick trace](../../results/cc/instability.txt)
and the archived original blocks in datasets/cc/validation_original.
This is a simulator artifact. Failure cannot be undone by resetting.

In validation and every subsequent internal run, zero motor inputs starting
one physics step **after** the first recorded failure. Continue passive
physics to the same horizon. Abort on clock reset or nonfinite work. Report
work through failure, raw final-window error including passive motion,
survivor tracking separately and full-horizon tilt. The fall indicator,
absorbing cost, success rule, active control before failure, sampling,
severities and gates are unchanged. The controller still processes frames
after termination but its output is disconnected and later decisions are
forced to abstain. Repeat the interrupted impulse block for matched secondary
metrics and check primary outcomes against the original. Use only amended
validation in analysis. No failed state is removed from the denominator.

Preflight and calibration had no warnings and retain the original active
tail for exact reproducibility. Their secondary post-failure metrics are
not comparable to those in validation. Official RoboGauge is unchanged.
