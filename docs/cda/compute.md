# Local compute budget for a 48-hour campaign

At `8082ab1`, a single queue of **two one-thread CPU workers** is enough
for a campaign the size of the [Go2 study](../cc/SCHEDULE.md). Start with
**4,000 physics steps/s aggregate** for scheduling, including contention.
Re-estimate after the first complete shards of each new workload. These
estimates apply to the CC simulator. New controller costs and scientific
outcomes remain unmeasured.

## Reproduce the timing check

Use the [prepared Linux environment and hashed RoboGauge assets](../cc/REPRODUCE.md)
at the repository root. A linked worktree can use an existing environment
by absolute path and a local `.cache/cf/RoboGauge` link to the verified
asset tree. Keep `PYTHONPATH` pinned to this checkout. These commands use
two distinct physical cores on the measured machine. Check `lscpu -e=CPU,CORE`
before selecting CPUs elsewhere.

```bash
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum -c results/cf/gauge_assets.sha256
for n in 2 1; do
  taskset -c 1,2 nice -n 10 .venv/bin/python -u scripts/cda_profile.py --workers "$n"
done
```

[The profiler](../../scripts/cda_profile.py) hides CUDA, limits process
affinity, and uses a fresh temporary output root for each invocation.
Split 900, replicate 0 supplies six disposable development keys at the
released levels. Exclude these keys from subsequent tests. CTS and MoE
share each draw. The nominal pass warms both actors, then each of the
12 controller-key pairs branches over the 12 released actions at tick
85 and again at 105 after a nominal roll-in. The check compares the
aligned histories at tick 85 and final no-op outcomes on both paths.
The last JSON record hashes the arrays in sorted field order, excluding timing
and file metadata. No deployment, test data or fit enters this check.

One pass per worker count on 2026-12-27, with other local jobs active.
Python 3.10.12, MuJoCo 3.3.7, NumPy 1.26.4 and PyTorch 2.5.1+cu121.
Warm time includes replay compression and reload. Cold time includes
worker startup and 22,200 nominal steps, excluding parent imports.

| Workers | Cold s | First s | Second s | Warm steps/s | Largest child RSS |
|---:|---:|---:|---:|---:|---:|
| 2 | 8.37 | 23.12 | 26.53 | 5,679 | 925 MiB |
| 1 | 12.06 | 51.18 | 50.33 | 2,778 | 925 MiB |

Both runs completed 282,000 warm steps with identical array SHA-256
`680947dc81a703693fe3c1875ce9c03aaafb232a1b238b9e9186152acb895ebd`.
Contention varied between passes. Treat these as short measurements.

## Cost model and allocation

The [collector](../../src/liteworld/cc/study.py) restores a snapshot for
each branch. A control tick costs 10 MuJoCo steps. With A candidate actions,
a prefix costs 850 steps, a full nominal trajectory 1,850, a first row
`850 + 1000 A` and each second row `1050 + 800 A`. The second collector
replays its prefix for **each distinct first action** on a controller-key
pair. Count that union before multiplying by the row cost. Also keep
per-arm budgets separate when reporting comparisons on shared replay.
Recompute these terms for other horizons, banks or collection algorithms.

For a **crossed continuation pilot**, suppose two starting controllers
each run to tick 85, try 12 actions for 15 ticks and fork at release
into two return controllers for the remaining 85 ticks. If simulator
state and controller histories can be shared exactly through release,
one key costs `2 × (850 + 12 × (150 + 2 × 850)) = 46,100` steps. For 32
keys per family across six families, allow 8,851,200 steps (37 min).
Repeating each maneuver for both tails instead costs 49,700 steps per
key (40 min total). These projections exclude extra actor inference for
history reconstruction. Time a matched shard before scaling that design.

The [release registry](../../results/cc/registry.jsonl) records 26,747
rows and 274,967,550 executed steps across 15 completed stages in
31,708 s (8,672 steps/s). This excludes the interrupted validation,
diagnostics, official Stress evaluation and gaps between phases. The
three second-probe evaluation stages alone used 20,760 s (65%).
Deduplicating identical reached states saves far more here than speeding
up small neural fits.

For a reproducible **sizing example**, keep the released six families,
two controllers, 12 actions after validation and three fit seeds.
Use the [locked counts](../cc/FITS.md) as a reference for costing only.
New experiments need their own split lock.

| Work | Maximum or fixed steps for this example | Hours at 4,000/s |
|---|---:|---:|
| Screen including the observed five extra calibration levels and 13-action validation | 10,168,000 | 0.71 |
| 960 first, 384 selection, 960 prefixes, at most 4 × 960 second, 576 margin rows | 65,750,400 | 4.57 |
| 2,048 evaluation pairs with one first and at most 12 second rows each | 288,051,200 | 20.00 |
| Total with maximum fan-out | 363,969,600 | 25.28 |

Allow up to **36 h for simulation** (518.4 million steps), 2 h for setup
and validation of inputs, 2 h for serial fits and freeze checks, 4 h for
analysis and verification, and 4 h for interruptions. These are ceilings
within one elapsed 48 h window. Do not restart the clock on resume.
At 36 h of simulation the example needs at least 2,809 steps/s. At the
measured single-worker rate, maximum fan-out takes 36.4 h and the actual
historical step count takes 27.5 h. If throughput falls, recalculate
remaining steps against the absolute
deadline. Drop optional development work first, preserve paired groups
and report any incomplete locked evaluation. Stop on a failed gate.

## Host limits and recovery

* **CPU and RAM.** The i5-10300H has four physical cores, eight logical
  CPUs (0–7), with sibling pairs 0/4, 1/5, 2/6, 3/7. The shell had
  `ulimit -u` 62,734 and `ulimit -n` 1,048,576. The provider scope's
  `pids.max` was 18,820, the user slice's 41,404. No finite CPU quota or
  memory limit appeared along this cgroup path. These ceilings include no
  reservation for this job. Available RAM varied around 3–5 GiB of 15 GiB,
  with 2 GiB swap nearly full. Use `free -h`, `/proc/pressure/memory` and
  per-child RSS before dispatch. If paging persists, finish the current
  shard, reduce to one worker and re-estimate. The collector concatenates
  all blocks in memory, so allow for both source blocks and the joined array.
* **Disk.** About 16.3 GiB available on the 94%-used 279 GiB volume,
  shared with `/tmp`. The prepared environment occupies 5 GiB. Reuse
  it. The historical replay ZIP is 55.4 MiB, unpacked files occupy
  about 65 MiB by `du`, and 42 weight files total 8.18 MiB. The matched
  profile wrote 76,323 bytes of NPZ payload for 36 rows. Allow 1 GiB
  for a comparable run with an archive and logs, measure again on changed
  schemas, and budget videos and extra worktrees separately. Check
  `df -h . /tmp` before duplicating outputs.
* **GPU.** Read-only `nvidia-smi` reported a GTX 1650 (compute capability
  7.5), driver 535.309.01, 4,096 MiB total and 3,854 MiB free at sampling.
  The historical 42 CUDA fits took 50.74 s for 17,280 updates with peak
  PyTorch allocation of 42.7 MiB, excluding driver and context overhead.
  Small CC-sized fits look feasible in isolation. Recheck free memory and
  serialize GPU jobs across worktrees. No CUDA training or runtime
  validation was performed here. MuJoCo and both TorchScript actors in
  [Sim](../../src/liteworld/cc/sim.py) run on CPU.

A one-thread CPU timing check on the 960 archived training rows took
7.72 s for the GRU and 2.48 s for the risk model. Both ran 240 updates
at seed 11 in sequence, with finite parameters and CUDA uninitialized.
The first timing includes optimizer initialization. This is a fallback
for new development work through the low-level Python API. No weights
were saved or compared to CUDA results. To repeat after unpacking
the release, with the thread exports above, run

```bash
LW_CC_ROOT="$PWD" CUDA_VISIBLE_DEVICES="" taskset -c 1 nice -n 10 .venv/bin/python -c 'import time, torch
from liteworld.cc import learn, study
from liteworld.cc.film import load_data
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
data = study.labels(load_data("train1"))
for kind in ("gru", "risk"):
    t = time.monotonic()
    model = learn.fit(data, kind, 11, 240, "cpu")
    print(kind, len(data["x"]), time.monotonic() - t)
    assert all(torch.isfinite(p).all() for p in model.parameters())
assert not torch.cuda.is_initialized()'
```

## Which commands resume

The installed `liteworld` entry point targets the earlier experiment.
Its `all --hours` pipeline and `--device` flag do not control CC. For
historical reproduction follow [the release sequence](../cc/REPRODUCE.md)
in an isolated output root, with `LW_WORKERS=2`. Avoid concurrent Stress
runs under this two-thread budget. Set fixed Unix-second deadlines
`LW_SCREEN_DEADLINE` and `LW_DEADLINE` once for the corresponding
protocol. The wrappers default to fresh 4 h and 24 h respectively when
unset. Do not infer a 48 h campaign deadline from them.

1. `bash scripts/cc_screen.sh` uses a fork pool for the frozen screen.
   `bash scripts/cc_study.sh gate` reads the validation and writes the
   authority decision. Check `authority.json` explicitly, since a failed
   gate can exit normally.
2. `bash scripts/cc_study.sh fit` uses a spawn pool for acquisition and
   calls CUDA for missing fits. It skips evaluation. The no-argument
   study command also fits if the freeze is absent, then evaluates.
   Check the freeze before invoking it. The screen and study locks
   are distinct per output root. The GPU lock resolves under the current
   checkout, so other worktrees can bypass it.
3. [Collection](../../src/liteworld/cc/screen.py) checks a manifest,
   writes temporary blocks then renames them. Chunk sizes are 8 for
   decisions and validation, 16 for nominal screens and prefixes. Resume
   the same tasks in the same order, root and code revision. A partial
   chunk repeats. Check actual NPZ offsets and readability against the
   manifest, since existing blocks are reused and the registry logs only
   completed calls with new work. Sum durable shard steps separately from
   attempted work after an interruption.
4. Each fit has a metadata JSON plus an atomic inference checkpoint.
   Interrupted fits restart from seed. There is no optimizer or mid-fit
   resume. The freeze binds action order, selector and weight hashes.
   For the release, `sha256sum -c results/cc/replay.sha256` passed, as
   did the CPU `scripts/cc_verify_fit.py` audit of the unpacked five
   fit-stage tables, 42 checkpoints and 19,008 selector decisions.
   The archived data and weights cover historical replay only.

## Wakeup and service checks

Read-only audit on this host. No timer, automation, power setting or
watchdog was changed. The local Orca CLI reported the app running. Its
`orchestration send --help` says unthreaded worker status is passive.
An exact-dispatch completion or escalation is actionable. A worker-owned
terminal can close on settlement. A local project automation accepts cron
and a scheduled precheck, but manual runs bypass the precheck. Session
reuse depends on a live previous automation session in an existing
workspace. A schedule alone does not guarantee delivery to a particular
coordinator chat.

The Orca shell lacked the user bus variables. The following read-only
checks reached the running systemd 249 user manager.

```bash
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
export DBUS_SESSION_BUS_ADDRESS="unix:path=$XDG_RUNTIME_DIR/bus"
systemctl --user is-system-running
systemctl --user show -p DefaultTasksMax -p DefaultTimeoutStopUSec
loginctl show-user "$USER" -p Linger -p State
systemd-inhibit --list
```

**Verify the target chat in the service environment.** The user manager's
`PATH` lacked `orca-ide` and its environment lacked Orca variables. With
the absolute CLI shim and a minimal environment containing HOME, USER,
that PATH and the two bus variables, `status` reported a running app but
`agent show` on the coordinator returned `agent_unknown`. Adding only
`ORCA_USER_DATA_PATH` from the originating session resolved the chat.
Capture that value and the absolute `ORCA_CLI_COMMAND` from the same
session. Check `"$ORCA_CLI_COMMAND" agent show "$coordinator_id" --json`
before relying on delivery. The CLI's `agent send` queues behind a busy
turn by default. Acceptance alone does not confirm a response.

The session was active with `Linger=no`. Do not count on surviving final
logout, reboot or suspend. AC was online, GNOME idle action on AC was
`nothing`, battery idle action was `suspend` after 1,200 s. Orca held a
sleep delay, which allows suspension after cleanup. A coordinator-owned
service should use explicit paths, one shared run lock, the original
wall-clock deadline and durable shard counts. Record last completed
offset and exit code. Check process state before any restart. A missing
heartbeat alone cannot establish that work stopped.
