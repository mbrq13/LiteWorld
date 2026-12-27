# Go2 backend probe on the GTX 1650

Measured locally on 2026-12-27 at LiteWorld `9862e7a`. The i5-10300H
has four physical cores. This run used one logical CPU (3), one simulation
worker, Linux, Python 3.10.12 and NumPy 1.26.4. The display GPU is a GTX
1650 (4 GiB, SM 7.5) with driver 535.309.01 reporting CUDA 12.2. No driver
or project dependency changes were made.

## Workload

[The probe](../../scripts/crs_backend_probe.py) starts the released CTS
controller on the verified RoboGauge Go2 with an 8 N·s impulse on disposable
key 900000000 (split 900). It restores the same tick-85 snapshot for
`noop` and `extend`, records 50 substep controls per arm, and checks that
scalar replay from the shared state and solver warm start reproduces both
tick-90 poses and velocities exactly. The platform stays at its default
transform and the impulse has ended. This trace format does not encode
other disturbances. No training or evaluation split, including 109–111,
was used.

The default batch repeats the pair 32 times across 64 worlds. Each pass runs
3,200 steps in total, or
100 ms per world at 2 ms per step. The batch contains **one distinct pair**.
Times exclude model loading, initial compilation, policy inference and
trace generation. CPU paths return full states and sensors. GPU paths
record positions and velocities on device and synchronize before stopping
the clock. Readback for error checks is outside timing. The CPU runs
float64. GPU runs use float32. Treat these rates as open-loop measurements
only. The live [controller loop](../../src/liteworld/cc/sim.py) recomputes
PD torque from each new state, runs the actor every ten steps and tracks
falls, energy and policy history.

## Results

**Keep native MuJoCo 3.3.7 for closed-loop collection.** The separate
[one-worker collector profile](../../scripts/cda_profile.py) reached
**3,380 steps/s** for 282,000 warm steps in 83.44 s with real CTS and
MoE rollouts on six disposable split-900 keys. Cold startup and 22,200
nominal steps took 10.72 s. Peak child RSS was 924 MiB. The payload hash
matched the [previous one- and two-worker profile](../cda/compute.md).
This run measured one worker only. It provides no new multicore scaling
estimate.

MuJoCo Warp merits a larger-batch pilot if torque control, controller
history and scoring stay on device. At 64 worlds it ran 2.34 times as
many open-loop steps per second as CPU batch replay. At two worlds CPU
batch replay was about 18 times faster. Compare on different contact
sequences and full closed-loop trajectories before using GPU rollouts
for decisions. There is no evidence here about success-rate agreement.

### Warm replay steps per wall second

Medians of five synchronized passes each, with other local work active.
[Raw samples and checks](backend_probe.json) include all timed repeats.
CPU contention varied across runs, especially for the short two-world
passes. Ratios are descriptive.

| Implementation | 2 worlds | 64 worlds | 256 worlds |
|---|---:|---:|---:|
| Scalar `mj_step` | 7,365 | 4,953 | — |
| Native `mujoco.rollout` | 8,588 | 5,728 | — |
| Native batch via one spawned worker, including IPC | 7,003 | 5,643 | — |
| MuJoCo Warp, CUDA graph | 478 | 13,420 | 37,691 |

The first two CPU rows time computation inside the child. The third
includes sending the initial state, warm start and controls to the same
warm process and returning full state and sensor arrays. The parent and
child share one CPU and execute simulation serially. Native rollout
matched scalar states and sensor readings exactly at every substep.
Returning states through the process boundary preserved their SHA-256.

At 64 worlds the terminal base height difference (`extend` minus
`noop`) was +25.33493 mm on CPU and +25.33478 mm on Warp. The maximum
absolute error in this contrast across 50 samples and all replicated
pairs was 0.00089 mm. Peak Euclidean base displacement error was
0.00133 mm or less. Maximum component errors were 2.01e-5 in qpos and
5.26e-4 in qvel (mixed units). These are short-horizon observations on a
single contact sequence per arm. GPU results varied slightly by batch size.

### What executed on this driver

* Warp 1.12.0 selected `cuda:0` and reported toolkit 12.9, driver API
  12.2 and no conditional graph support. MuJoCo Warp 3.5.0.2 warned that
  capture can be unreliable below 12.3. Setting
  `model.opt.graph_conditional = False` and replaying a regular one-step
  graph worked. The probe retains the model's 100 solver iterations,
  provisions 32 contacts and 128 constraints per world, preloads controls
  and copies both output arrays on device. In a separate uncached two-world
  startup, Warp logged 192 s in 24 module builds including Newton. Cached
  setup from the first step through capture and first 64-world pass took
  1.76 s, excluding imports and model transfer.
* [Newton 1.0.0](https://pypi.org/project/newton/1.0.0/) specifies driver
  545 or newer. Its semi-implicit solver still advanced a free unit-mass
  particle at 2 ms on this device. Height went from 1 to 0.99996078 m,
  agreeing with gravity within 1e-7 m. This only tests a kernel on an
  unsupported driver. The Go2 benchmark calls MuJoCo Warp directly with
  MuJoCo 3.5.0 as pinned by Newton's sim extra. Its numerical differences
  therefore also include a host MuJoCo version change.
* MJX 3.3.7 with JAX 0.4.35 and its CUDA 12 plugin selected the GTX
  1650 with CPU fallback disabled. The driver clears the [JAX CUDA 12
  threshold](https://docs.jax.dev/en/latest/installation.html#nvidia-gpu).
  JIT sum of 0 through 9 was 45. A sphere dropped onto a plane for 50
  steps reached 0.046663489 m versus CPU 0.046663487 m. However,
  `mjx.put_model` on the actual robot raised `NotImplementedError` for
  cylinder–box collisions. We kept the collision model intact. There
  is no MJX-JAX Go2 timing. Optional Warp import messages in this separate
  environment do not prevent the JAX tests.

## Reproduce

Start at the checkout root with the [verified RoboGauge assets and locked
Python environment](../cc/REPRODUCE.md). The paths below reflect the
linked worktree on this machine. An entry in each isolated environment's
search path supplies the existing Torch 2.5.1+cu121 installation and NVIDIA
libraries read-only. All installations target the new environments. The
GPU modes take a nonblocking exclusive lock on
`/home/mbrq/Personal/LiteWorld/.cache/cc/gpu.lock` and exit 75 if busy.
Pass `--lock` on other hosts to use their shared lock. Keep caches local
and run GPU phases in sequence. In a new linked worktree, create
`.cache/cf/RoboGauge` as a symlink to the verified asset tree first.

```bash
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XDG_CACHE_HOME="$PWD/.cache/probe" CUDA_CACHE_PATH="$PWD/.cache/probe/cuda"
base=/home/mbrq/Personal/LiteWorld/.venv/lib/python3.10/site-packages
sha256sum --quiet -c results/cf/gauge_assets.sha256
probe=scripts/crs_backend_probe.py
trace=.cache/paired.npz  # fresh file, exclusive create
uv venv --python /usr/bin/python3 .venv-probe
uv pip install --no-cache --python .venv-probe/bin/python numpy==1.26.4 mujoco==3.3.7
printf '%s\n' "$base" > .venv-probe/lib/python3.10/site-packages/torch-read-only.pth
taskset -c 3 nice -n 10 .venv-probe/bin/python "$probe" cpu "$trace"

uv venv --python /usr/bin/python3 .venv-warp
uv pip install --no-cache --python .venv-warp/bin/python numpy==1.26.4 \
  'newton[sim]==1.0.0' warp-lang==1.12.0
printf '%s\n' "$base" > .venv-warp/lib/python3.10/site-packages/torch-read-only.pth
taskset -c 3 nice -n 10 .venv-warp/bin/python "$probe" warp "$trace"
```

Use `--worlds 2` for a single pair and `--worlds 256` for the large Warp
batch. CPU invocations each need a fresh trace path. Before adding MJX,
uninstall the heavy dependencies from the disposable Warp environment
to stay within the disk budget. This uses the existing cu121 libraries
and Triton's ptxas 12.4.99 and libdevice. No CUDA version checks are disabled.

```bash
uv pip uninstall --python .venv-warp/bin/python warp-lang newton newton-actuators \
  mujoco-warp mujoco numpy pyopengl
uv pip install --no-cache --python .venv-probe/bin/python mujoco-mjx==3.3.7 \
  jax==0.4.35 jax-cuda12-plugin==0.4.35 numpy==1.26.4 mujoco==3.3.7
mkdir -p .cache/xla/nvvm
ln -s "$base/triton/backends/nvidia/lib" .cache/xla/nvvm/libdevice
ln -s "$base/triton/backends/nvidia/bin" .cache/xla/bin
LD_LIBRARY_PATH="$(printf '%s:' "$base"/nvidia/*/lib)" \
  PATH="$base/triton/backends/nvidia/bin:$PATH" \
  XLA_FLAGS="--xla_gpu_cuda_data_dir=$PWD/.cache/xla" \
  taskset -c 3 nice -n 10 .venv-probe/bin/python "$probe" mjx "$trace"
taskset -c 3 nice -n 10 .venv-probe/bin/python scripts/cda_profile.py --workers 1
```
