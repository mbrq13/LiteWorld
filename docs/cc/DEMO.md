# Matched Go2 demonstration

[Watch the full comparison](../../media/comparison.mp4) · [Preview](../../media/preview.gif) · [Source](../../src/liteworld/cc/demo.py) · [Physics and scoring](PHYSICS.md)

The left and right panels run two copies of the frozen CTS100 export. The
right panel also runs the static LiteWorld selector trained with seed 11.
Both copies start from the same pose, joint state, command, memory and
perturbation draw. Each solves its own MuJoCo dynamics. A single camera
tracks the horizontal midpoint of the two bases with fixed height,
distance, orientation and illumination.

## Run from a checkout

Follow [installation](INSTALL.md) through the Go2 asset download. Use the
repository root and the active environment. The demo reads a few rows
directly from the checked-in replay archive, so unpacking is optional.

```bash
export PYTHONPATH="$PWD/src" LW_CC_ROOT="$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m liteworld.cc.demo --check
```

This executes all eight rollouts on CPU with no display, renderer or
video dependencies. Each trial checks the two poses, velocities and
observation histories at every tick through the first decision and
throughout nominal walking. At 3.70 s it checks both live actions and all
eight archived endpoint fields per branch for exact agreement. The
outcome rows are read only after the trial. A mismatch stops execution.
Floating-point kernels can vary across machines. Use the pinned Linux
environment and thread settings for comparison.

For interactive playback on a graphical desktop, install FFplay (part of
the Ubuntu `ffmpeg` package) and run the following command. Press **Space**
to pause or resume, **S** to advance one frame while paused, or **Q** to
exit. Each invocation simulates the four cases from reset. A slow renderer
can limit wall-clock playback.

```bash
python -m liteworld.cc.demo --interactive
```

For offline export with EGL and FFmpeg including libx264, run one of
these commands. Both regenerate the [report frames](../../paper/frames).
Both also write [base clearance](../../paper/frames/clearance.csv) for
key 7040003. Each row gives the control boundary tick (0–185) and the
CTS100 and augmented base heights in metres above the current floor.
Divide the tick by 50 for seconds from reset. Failure detection runs at
500 Hz and can occur between these samples. The second command also
replaces the 1920 × 1080 MP4 and animated GIF in
`media/`. Rendering requires an OpenGL implementation, even headlessly.
Pixel values and compressed file sizes may differ across drivers and
codec versions.

```bash
MUJOCO_GL=egl python -m liteworld.cc.demo --stills
MUJOCO_GL=egl python -m liteworld.cc.demo --export
```

## Interpreting the film

Each segment shows 3.70 s of simulated time at half speed, then holds the
final frame for 1.60 s. The MP4 uses one frame per 20 ms control tick
at 25 frames/s. The preview samples the first segment at a lower frame
rate. Blue ticks on the time axis mark the two probes. Orange spans show
active intervention ticks up to failure or expiry. Black marks the onset
of a persistent 50% gain loss on all twelve actuators in the three
disturbed cases. The nominal trial has no change in dynamics.

| Video time | Key | Loss onset | Choice at 1.70 s | Choice at 2.10 s | Frozen → augmented |
|---|---:|---:|---|---|---|
| 0–9 s | 7040003 | 1.58 s | crouch | abstain | fall → success |
| 9–18 s | 7040000 | 1.52 s | left | abstain | tracking miss → success |
| 18–27 s | 9060000 | — | abstain | abstain | success → success |
| 27–36 s | 7040012 | 1.54 s | extend | crouch | success → fall |

Cases were chosen after evaluation to illustrate distinct outcomes. In
archive order these are the first actuator save from a fall, first
actuator save from a tracking miss, first sham and first actuator harm.
The preview and paper show the first segment only. For context, the
96 CTS actuator keys for this particular fit include 48 gains, 2 losses
and 46 unchanged binary outcomes. The four examples do not estimate
performance. See [all results by family](../../results/cc/families.csv)
for the pooled estimates.

The readout uses height above the plane and the trailing 0.5 s mean
body-frame planar velocity error relative to the original command.
The latter appears only after a full window. A fall includes clearance
below 0.16 m, even if the robot never rolls over. The simulator sets
motor commands to zero after failure. Subsequent passive motion cannot
restore success. In the last clip the second intervention is interrupted
by failure during tick 113. Final success also requires the yaw-rate and
upright criteria in the [scoring contract](PHYSICS.md).
