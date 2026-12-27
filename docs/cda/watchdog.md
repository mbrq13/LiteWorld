# Local campaign monitor

Run the bounded queue from the repository root with the local Linux Orca IDE
profile inherited. The program uses one monitor lock per queue, a separate
attempt lock, and the same exclusive GPU lock as the historical CC fits.
Use a fresh state directory for a revised queue, and pass the first phase's
state to carry forward its absolute 48-hour deadline.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=egl
.venv/bin/python -m liteworld.campaign.watchdog \
  configs/cda_watchdog_smoke.json runs/cda/watchdog-smoke-local --interval 1
.venv/bin/python -m liteworld.campaign.watchdog \
  configs/cda_watchdog_smoke.json runs/cda/model-probe --probe-luna
```

For the campaign, set `--orca` to the resolved `ORCA_CLI_COMMAND` and
`--recipient` to the coordinating chat's `orca_session_id:` value. Preserve
`ORCA_USER_DATA_PATH` when starting the process outside this IDE. The
monitor uses supported `orca agent send` for user-authorized coordinator
wakeups. Worker-only escalation mail from the standalone process was rejected.
A completion message via the chat route was accepted into the coordinator's
queue. Each status event has a durable receipt. An interrupted send with
unknown delivery is retained for inspection.

Use `--luna` after verifying the unattended probe. The exact model is
`gpt-5.6-luna` with `low` effort, the interval is 90 seconds, and the
prompt supplies numeric metrics and bounded diagnostic codes. The model's
classification is advisory. The queue checks exits and prerequisites to
activate the next approved job. If Codex fails during an enabled run,
deterministic checks continue and the next provider probe is delayed 15
minutes. Worker triage follows coordinator wakeup and uses isolated Orca
worktrees with GPT-6.3-Astra High.

All queues and manual probes share `runs/cda/luna.lock`. A queue skips a
sample if another phase is already classifying. Local monitoring reads
host CPU totals, in-process CPU where available, GPU telemetry, and optional
atomic experiment progress records. Worker triage is initiated by the active
coordinator from a received event, with one owner for any repair or restart.

In the initial toy schedule, `toy-completes` exited 0, `toy-fails` exited 7,
and `toy-blocked` never ran. The queue stopped after recording all three
transitions. The provider listed both exact model identifiers and reasoning
levels. An initial unattended one-word probe answered `HEALTHY`. Subsequent
structured invocations returned a workspace usage limit, so calibration
and authority ran with deterministic monitoring.

Each job owns its logs and defines a hard timeout. To enable one or two
retries, register a separate resume command and a checkpoint that the
failed attempt updates. Sharded acquisitions resume completed cells.
A runner whose process disappears has unknown child liveness and is not
automatically restarted. A PID is verified against the Linux process birth
time before sending a cancellation signal. To cancel a live queue, create
its `cancel` file. Its runner signals the experiment process group and
waits before releasing its claim. For a multi-phase campaign, stop subsequent
queues as well. The process exits after the registered jobs settle or
the time budget expires.
